"""
RAG Service — ChromaDB + sentence-transformers.
Supports live add/remove of document sources without restart.
"""

import logging
import threading
from pathlib import Path

logger = logging.getLogger("rag_service")

KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge"
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80


def _chunk(text: str) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 40]


class RAGService:
    def __init__(self):
        self._collection = None
        self._model      = None
        self._ready      = False
        self._lock       = threading.Lock()
        self._sources: set[str] = set()
        self._load()

    # ── startup ──────────────────────────────────────────────────────────────

    def _load(self):
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            client = chromadb.Client()
            self._collection = client.get_or_create_collection("knowledge")

            # Index any pre-existing .txt files in knowledge/
            total = 0
            if KNOWLEDGE_DIR.exists():
                for path in KNOWLEDGE_DIR.glob("*.txt"):
                    n = self._index_text(path.read_text(encoding="utf-8"), path.name)
                    total += n
                    logger.info(f"RAG: loaded {n} chunks from {path.name}")

            self._ready = True
            logger.info(f"✓ RAG ready — {total} chunks indexed")

        except ImportError as e:
            logger.warning(f"RAG disabled (missing: {e})")
        except Exception as e:
            logger.error(f"RAG load error: {e}", exc_info=True)

    # ── internal ─────────────────────────────────────────────────────────────

    def _index_text(self, text: str, source: str) -> int:
        """Chunk + embed + upsert. Returns number of chunks added."""
        chunks = _chunk(text)
        if not chunks:
            return 0

        ids        = [f"{source}__chunk_{i}" for i in range(len(chunks))]
        embeddings = self._model.encode(chunks).tolist()

        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": source}] * len(chunks),
        )
        self._sources.add(source)
        return len(chunks)

    # ── public API ────────────────────────────────────────────────────────────

    def add_from_text(self, text: str, source: str) -> int:
        """
        Add (or replace) a document source. Thread-safe.
        Returns number of chunks indexed.
        """
        if not self._ready:
            return 0

        with self._lock:
            # Delete old chunks for this source before re-indexing
            self.remove_source(source, _locked=True)
            n = self._index_text(text, source)
            logger.info(f"RAG: upserted {n} chunks from '{source}'")
            return n

    def remove_source(self, source: str, _locked: bool = False) -> bool:
        """Delete all chunks belonging to a source. Returns True if found."""
        if not self._ready or not self._collection:
            return False

        def _do():
            try:
                # Get all IDs for this source
                results = self._collection.get(where={"source": source})
                ids = results.get("ids", [])
                if ids:
                    self._collection.delete(ids=ids)
                self._sources.discard(source)
                logger.info(f"RAG: removed {len(ids)} chunks from '{source}'")
                return len(ids) > 0
            except Exception as e:
                logger.warning(f"RAG remove_source error: {e}")
                return False

        if _locked:
            return _do()
        with self._lock:
            return _do()

    def query(self, text: str, top_k: int = 3) -> str:
        if not self._ready or not self._collection or self._collection.count() == 0:
            return ""
        try:
            emb     = self._model.encode([text]).tolist()
            results = self._collection.query(
                query_embeddings=emb,
                n_results=min(top_k, self._collection.count()),
            )
            chunks = results.get("documents", [[]])[0]
            if not chunks:
                return ""
            context = "\n\n---\n\n".join(chunks)
            logger.info(f"RAG: retrieved {len(chunks)} chunks")
            return f"[Relevant Knowledge]\n{context}"
        except Exception as e:
            logger.warning(f"RAG query error: {e}")
            return ""

    def list_sources(self) -> list[str]:
        return sorted(self._sources)

    @property
    def doc_count(self) -> int:
        if self._collection:
            try:
                return self._collection.count()
            except Exception:
                pass
        return 0

    @property
    def ready(self) -> bool:
        return self._ready


# Singleton
rag = RAGService()
