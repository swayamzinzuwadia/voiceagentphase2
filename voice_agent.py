"""
Voice Agent V2 — FastAPI WebSocket server.
Pipeline: Browser Mic → VAD → STT → RAG → LLM → TTS → Speaker
Features: Agent persistence, barge-in interruption, multilingual, cost tracking.
"""

import os, json, wave, logging, asyncio, re, uuid
from io import BytesIO
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("voice_agent")
PORT = int(os.getenv("PORT", "8000"))

from services import stt_service, tts_service
from services.llm_service import LLMService
from services.rag_service import rag
from services.doc_parser import parse as parse_doc

# ─── Agents directory ─────────────────────────────────────────────────────────
AGENTS_DIR = Path("agents")
AGENTS_DIR.mkdir(exist_ok=True)

# ─── Agent Config ─────────────────────────────────────────────────────────────

@dataclass
class AgentConfig:
    id:            str  = ""
    name:          str  = "Assistant"
    persona:       str  = "a helpful AI voice assistant"
    company:       str  = ""
    location:      str  = ""
    offer:         str  = ""
    custom_prompt: str  = ""
    created_at:    str  = ""
    configured:    bool = False

    def build_system_prompt(self) -> str:
        base = self.custom_prompt if self.custom_prompt else self._auto_prompt()
        # Call-like brevity instruction always appended
        call_style = (
            " Keep responses under 2 sentences. "
            "Be direct, warm, and conversational — like a real phone call. "
            "Never use lists or markdown."
        )
        return base + call_style

    def _auto_prompt(self) -> str:
        parts = [f"You are {self.name}, {self.persona}."]
        if self.company:   parts.append(f"You work for {self.company}.")
        if self.location:  parts.append(f"The company is located in {self.location}.")
        if self.offer:     parts.append(f"You are offering: {self.offer}.")
        parts.append(
            "Use the knowledge provided to answer questions accurately. "
            "No markdown, no bullet points."
        )
        return " ".join(parts)

    def save(self) -> Path:
        if not self.id:
            slug = re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")
            self.id = f"{slug}-{int(datetime.now().timestamp())}"
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        path = AGENTS_DIR / f"{self.id}.json"
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2))
        logger.info(f"Agent saved: {path}")
        return path

    @classmethod
    def load(cls, agent_id: str) -> "AgentConfig":
        path = AGENTS_DIR / f"{agent_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Agent '{agent_id}' not found")
        return cls(**json.loads(path.read_text()))


# Global active agent (shared across WebSocket sessions)
agent_config = AgentConfig()

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="Voice Agent V2", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─── Voice session with barge-in support ─────────────────────────────────────

class VoiceSession:
    def __init__(self, ws: WebSocket):
        self.ws            = ws
        self.llm           = LLMService()
        self.buf           = bytearray()
        self.recording     = False
        self.session_cost  = 0.0
        self.pipeline_task: Optional[asyncio.Task] = None
        self.speaking      = False  # True while TTS audio is being streamed

    async def _send(self, **kw):  await self.ws.send_json(kw)
    async def _status(self, s, m=""): await self._send(type="status", status=s, message=m)

    def cancel_pipeline(self):
        """Cancel any in-flight pipeline task (barge-in)."""
        if self.pipeline_task and not self.pipeline_task.done():
            self.pipeline_task.cancel()
            logger.info("[BARGE-IN] Pipeline task cancelled")
        self.speaking = False

    async def run_pipeline(self):
        if len(self.buf) < 8000:
            await self._status("idle", "Too short — speak a little longer")
            return

        wav_bytes = _pcm_to_wav(bytes(self.buf))
        self.buf.clear()
        loop = asyncio.get_event_loop()

        try:
            # ── STT ──────────────────────────────────────────────────────────
            await self._status("transcribing", "Transcribing…")
            transcript, stt_provider, lang = await loop.run_in_executor(
                None, stt_service.transcribe, wav_bytes
            )

            audio_secs = 2.0
            stt_cost = audio_secs / 60 * (0.006 if stt_provider == "sarvam" else 0.0043)

            if not transcript:
                await self._status("idle", "No speech detected — try again")
                return

            lang_label = {
                "en-IN": "English", "hi-IN": "Hindi",
                "mr-IN": "Marathi", "gu-IN": "Gujarati",
            }.get(lang, lang)
            await self._send(type="transcript", text=transcript, lang=lang_label)
            logger.info(f"[{stt_provider.upper()}][{lang_label}] '{transcript}'")

            # ── RAG ──────────────────────────────────────────────────────────
            await self._status("thinking", "Thinking…")
            rag_context = await loop.run_in_executor(None, rag.query, transcript)

            # ── LLM ──────────────────────────────────────────────────────────
            LANG_STYLE = {
                "English":  "IMPORTANT: Reply in English only.",
                "Hindi":    "IMPORTANT: Reply in Hinglish — mix Hindi and English naturally, Roman script only. Example: 'Aapko humara offer sunna chahiye, it's really amazing!' Never use Devanagari script.",
                "Gujarati": "IMPORTANT: Reply mixing Gujarati and English, Roman script only. Use Gujarati words like: kem cho, shu, avjo, chhe, tamne, saras, majama, hu. Example: 'Kem cho! Tamne ek saras offer chhe, you should definitely check it out!' Do NOT use Marathi or Hindi words.",
                "Marathi":  "IMPORTANT: Reply mixing Marathi and English, Roman script only. Use Marathi words like: kay, kasa, aahe, mhanje, bagh, tumhala, amhi, bara, chal, khup, dya. Example: 'Kay sangto, tumhala ek khup chhan offer aahe, please ya bagha!' Do NOT use Gujarati words like chhe/kem/avjo. Do NOT use Devanagari script.",
            }
            lang_instr = LANG_STYLE.get(lang_label, f"Reply in {lang_label}.")
            system_prompt = agent_config.build_system_prompt()
            # Prepend language instruction so it's highest priority for the model
            combined_prompt = lang_instr + "\n\n" + system_prompt
            llm_result = await loop.run_in_executor(
                None, self.llm.respond, transcript, rag_context, combined_prompt
            )
            reply             = llm_result["reply"]
            prompt_tokens     = llm_result["prompt_tokens"]
            completion_tokens = llm_result["completion_tokens"]
            llm_cost          = llm_result["llm_cost"]

            # Send native-script reply to UI (display as-is)
            await self._send(type="response", text=reply)

            # TTS text is the reply directly — LLM already writes in Roman script
            # (Hinglish / Gujarish: no Devanagari or Gujarati script to transliterate)
            tts_text = reply

            # ── TTS ──────────────────────────────────────────────────────────
            await self._status("speaking", f"Speaking ({lang_label})…")
            self.speaking = True
            audio_bytes, tts_cost = await loop.run_in_executor(
                None, tts_service.synthesize, tts_text, lang
            )

            # Check if barge-in happened while TTS was generating
            if not self.speaking:
                logger.info("[BARGE-IN] TTS skipped — user already speaking")
                return

            await self.ws.send_bytes(audio_bytes)
            self.speaking = False

            # ── Cost ─────────────────────────────────────────────────────────
            turn_total        = stt_cost + llm_cost + tts_cost
            self.session_cost += turn_total
            await self._send(
                type="cost",
                stt_provider=stt_provider,
                detected_lang=lang_label,
                stt_cost=round(stt_cost, 6),
                llm_tokens={"prompt": prompt_tokens, "completion": completion_tokens},
                llm_cost=round(llm_cost, 6),
                tts_provider="Cartesia",
                tts_chars=len(tts_text),
                tts_cost=round(tts_cost, 6),
                turn_total=round(turn_total, 6),
                session_total=round(self.session_cost, 6),
            )
            logger.info(
                f"💰 STT=${stt_cost:.5f} LLM=${llm_cost:.5f} "
                f"TTS=${tts_cost:.5f} Session=${self.session_cost:.5f}"
            )
            await self._status("idle", "Ready")

        except asyncio.CancelledError:
            self.speaking = False
            await self._status("recording", "Listening…")  # Resume recording after barge-in
            raise
        except Exception as e:
            self.speaking = False
            logger.error(f"Pipeline error: {e}", exc_info=True)
            try:
                await self._status("idle", f"Error: {str(e)[:80]}")
            except Exception:
                pass


# ─── WebSocket ────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = VoiceSession(websocket)
    logger.info("WebSocket connected")
    await session._status("idle", "Ready")

    try:
        while True:
            msg = await websocket.receive()

            if "text" in msg:
                data = json.loads(msg["text"])
                cmd  = data.get("command", "")

                if cmd == "start_recording":
                    session.buf.clear()
                    session.recording = True
                    await session._status("recording", "Listening…")

                elif cmd == "stop_recording":
                    session.recording = False
                    await session._status("processing", "Processing…")
                    # Run pipeline as a cancellable task
                    session.pipeline_task = asyncio.create_task(session.run_pipeline())

                elif cmd == "barge_in":
                    # User spoke while agent was talking — cancel TTS / LLM
                    session.cancel_pipeline()
                    session.buf.clear()
                    session.recording = True
                    await session._send(type="barge_in")   # tell frontend to clear audio queue
                    await session._status("recording", "Listening…")
                    logger.info("[BARGE-IN] Activated by client")

                elif cmd == "reset":
                    session.cancel_pipeline()
                    session.llm.reset()
                    session.buf.clear()
                    session.session_cost = 0.0
                    await session._status("idle", "Conversation reset")

                elif cmd == "ping":
                    await session._send(type="pong")

            elif "bytes" in msg and session.recording:
                session.buf.extend(msg["bytes"])

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)


# ─── Agent Config endpoints ───────────────────────────────────────────────────

@app.post("/configure")
async def configure_agent(request: Request):
    data = await request.json()
    # Preserve existing ID if reconfiguring the same agent
    existing_id = data.get("id", agent_config.id or "")

    agent_config.id            = existing_id
    agent_config.name          = data.get("name", "Assistant")
    agent_config.persona       = data.get("persona", "a helpful AI voice assistant")
    agent_config.company       = data.get("company", "")
    agent_config.location      = data.get("location", "")
    agent_config.offer         = data.get("offer", "")
    agent_config.custom_prompt = data.get("custom_prompt", "")
    agent_config.configured    = True

    path = agent_config.save()
    prompt = agent_config.build_system_prompt()
    logger.info(f"Agent '{agent_config.name}' configured & saved → {path}")
    return {"ok": True, "agent": asdict(agent_config), "system_prompt": prompt}


@app.get("/agents")
async def list_agents():
    agents = []
    for p in sorted(AGENTS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            agents.append(json.loads(p.read_text()))
        except Exception:
            pass
    return agents


@app.get("/agents/{agent_id}")
async def get_agent(agent_id: str):
    try:
        return asdict(AgentConfig.load(agent_id))
    except FileNotFoundError:
        raise HTTPException(404, f"Agent '{agent_id}' not found")


@app.post("/agents/{agent_id}/activate")
async def activate_agent(agent_id: str):
    """Load a saved agent as the active one."""
    global agent_config
    try:
        agent_config = AgentConfig.load(agent_id)
        agent_config.configured = True
        logger.info(f"Activated agent: '{agent_config.name}' ({agent_id})")
        return {"ok": True, "agent": asdict(agent_config)}
    except FileNotFoundError:
        raise HTTPException(404, f"Agent '{agent_id}' not found")


@app.delete("/agents/{agent_id}")
async def delete_agent(agent_id: str):
    path = AGENTS_DIR / f"{agent_id}.json"
    if not path.exists():
        raise HTTPException(404, "Agent not found")
    path.unlink()
    return {"ok": True, "deleted": agent_id}


@app.get("/agent-status")
async def agent_status():
    return {
        **asdict(agent_config),
        "system_prompt": agent_config.build_system_prompt(),
        "rag_chunks":    rag.doc_count,
        "rag_sources":   rag.list_sources(),
    }


# ─── Document upload ──────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed = {"txt", "pdf", "docx", "doc"}
    ext = file.filename.lower().rsplit(".", 1)[-1]
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported type: .{ext}")
    data = await file.read()
    try:
        text = parse_doc(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse file: {e}")
    if not text.strip():
        raise HTTPException(422, "File appears empty or has no extractable text.")
    n = rag.add_from_text(text, file.filename)
    logger.info(f"Uploaded '{file.filename}' → {n} chunks")
    return {"ok": True, "source": file.filename, "chunks_added": n,
            "total_chunks": rag.doc_count, "all_sources": rag.list_sources()}


@app.delete("/source/{source_name:path}")
async def delete_source(source_name: str):
    found = rag.remove_source(source_name)
    return {"ok": True, "removed": found,
            "total_chunks": rag.doc_count, "all_sources": rag.list_sources()}


# ─── Health + Twilio ─────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "rag_chunks": rag.doc_count}

@app.post("/twilio/voice")
async def twilio_voice(request: Request):
    twiml = '<?xml version="1.0"?><Response><Say>Voice agent coming soon.</Say></Response>'
    return PlainTextResponse(twiml, media_type="text/xml")

# ─── Static ───────────────────────────────────────────────────────────────────

Path("static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root(): return FileResponse("static/index.html")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _pcm_to_wav(pcm: bytes, rate: int = 16000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2)
        wf.setframerate(rate); wf.writeframes(pcm)
    return buf.getvalue()


def _transliterate(text: str, source_lang: str) -> str:
    """
    Transliterate native-script text (Gujarati, Marathi) to Roman script
    using Sarvam AI /transliterate, so Cartesia TTS can pronounce it correctly.
    Falls back to original text on error.
    """
    import requests as req
    sarvam_key = os.getenv("SARVAM_API_KEY", "")
    if not sarvam_key:
        return text
    try:
        resp = req.post(
            "https://api.sarvam.ai/transliterate",
            headers={"api-subscription-key": sarvam_key, "Content-Type": "application/json"},
            json={
                "input": text,
                "source_language_code": source_lang,
                "target_language_code": "en-IN",   # Roman script output
            },
            timeout=10,
        )
        if resp.ok:
            return resp.json().get("transliterated_text", text)
        logger.warning(f"[Transliterate] {resp.status_code}: {resp.text[:120]}")
    except Exception as e:
        logger.warning(f"[Transliterate] failed: {e}")
    return text  # fallback: send original text



if __name__ == "__main__":
    logger.info(f"🎤  Voice Agent V2 → http://localhost:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False, log_level="warning")