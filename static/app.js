/* =====================================================================
   Voice Agent V2 — app.js
   Features: WebSocket, VAD, barge-in, saved agents, conversation export
   ===================================================================== */

const WS_URL = `ws://${location.host}/ws`;
const SAMPLE_RATE = 16000;
const SILENCE_RMS = 0.012;
const SILENCE_TTL = 1600;
const BARGE_RMS = 0.020;   // threshold to trigger barge-in while agent speaks

// ── DOM: Setup ────────────────────────────────────────────────────────────
const setupScreen = document.getElementById("setupScreen");
const mainApp = document.getElementById("mainApp");
const setupError = document.getElementById("setupError");
const createAgentBtn = document.getElementById("createAgentBtn");
const setupFileTags = document.getElementById("setupFileTags");
const setupDropZone = document.getElementById("setupDropZone");
const setupFileInput = document.getElementById("setupFileInput");
const savedSection = document.getElementById("savedAgentsSection");
const agentGallery = document.getElementById("agentGallery");

// ── DOM: Main ─────────────────────────────────────────────────────────────
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const micHint = document.getElementById("micHint");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const conversation = document.getElementById("conversation");
const resetBtn = document.getElementById("resetBtn");
const reconfigBtn = document.getElementById("reconfigBtn");
const downloadBtn = document.getElementById("downloadBtn");
const canvas = document.getElementById("visualizer");
const ctx2d = canvas.getContext("2d");
const bargeHint = document.getElementById("bargeHint");
const headerAgentName = document.getElementById("headerAgentName");

// ── DOM: Cost ─────────────────────────────────────────────────────────────
const costSttProvider = document.getElementById("costSttProvider");
const costStt = document.getElementById("costStt");
const costLlmTokens = document.getElementById("costLlmTokens");
const costLlm = document.getElementById("costLlm");
const costTtsChars = document.getElementById("costTtsChars");
const costTts = document.getElementById("costTts");
const costTurnTotal = document.getElementById("costTurnTotal");
const costSessionTotal = document.getElementById("costSessionTotal");

// ── DOM: Knowledge ─────────────────────────────────────────────────────────
const mainDropZone = document.getElementById("mainDropZone");
const mainFileInput = document.getElementById("mainFileInput");
const uploadToast = document.getElementById("uploadToast");
const sourceList = document.getElementById("sourceList");

// ── State ─────────────────────────────────────────────────────────────────
let ws = null;
let recording = false;
let isSpeaking = false;   // true while agent audio is playing/about to play
let audioCtx = null;
let analyser = null;
let mediaStream = null;
let processor = null;
let silenceTimer = null;
let animFrame = null;
let audioQueue = [];
let isPlaying = false;
let pendingFiles = [];
let conversationLog = [];      // [{role, text, lang, time}]

// Always-on barge-in monitoring
let bargeCtx = null;
let bargeStream = null;
let bargeProcessor = null;

// ═══════════════════════════════════════════════════════════════
// SETUP SCREEN
// ═══════════════════════════════════════════════════════════════

function switchTab(t) {
    ["Quick", "Prompt"].forEach(n => {
        document.getElementById(`tab${n}`).classList.toggle("active", n.toLowerCase() === t);
        document.getElementById(`panel${n}`).classList.toggle("active", n.toLowerCase() === t);
    });
}

setupFileInput.addEventListener("change", () => addSetupFiles([...setupFileInput.files]));
setupDropZone.addEventListener("dragover", e => { e.preventDefault(); setupDropZone.classList.add("drag-over"); });
setupDropZone.addEventListener("dragleave", () => setupDropZone.classList.remove("drag-over"));
setupDropZone.addEventListener("drop", e => {
    e.preventDefault(); setupDropZone.classList.remove("drag-over");
    addSetupFiles([...e.dataTransfer.files]);
});

function addSetupFiles(files) {
    files.forEach(f => { if (!pendingFiles.find(x => x.name === f.name)) pendingFiles.push(f); });
    renderSetupTags();
}
function removeSetupFile(i) { pendingFiles.splice(i, 1); renderSetupTags(); }
function renderSetupTags() {
    setupFileTags.innerHTML = pendingFiles.map((f, i) =>
        `<div class="file-tag">📄 ${f.name}<span class="file-tag-remove" onclick="removeSetupFile(${i})">✕</span></div>`
    ).join("");
}

// ── Agent gallery ─────────────────────────────────────────────────────────
async function loadSavedAgents() {
    try {
        const agents = await fetch("/agents").then(r => r.json());
        if (!agents.length) return;
        savedSection.classList.remove("hidden");
        agentGallery.innerHTML = agents.map(a => `
      <div class="agent-card" onclick="activateAgent('${a.id}')">
        <button class="agent-card-del" onclick="event.stopPropagation();deleteAgent('${a.id}', this)">🗑</button>
        <div class="agent-card-name">${a.name}</div>
        <div class="agent-card-meta">${a.persona}${a.company ? ` · ${a.company}` : ""}</div>
        <div class="agent-card-date">${a.created_at ? a.created_at.substring(0, 10) : ""}</div>
      </div>`).join("");
    } catch { }
}

async function activateAgent(id) {
    try {
        const res = await fetch(`/agents/${id}/activate`, { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail);
        enterMainApp(data.agent);
    } catch (err) {
        setupError.textContent = `Error: ${err.message}`;
    }
}

async function deleteAgent(id, btn) {
    btn.closest(".agent-card").style.opacity = "0.4";
    await fetch(`/agents/${id}`, { method: "DELETE" });
    await loadSavedAgents();
}

// ── Create agent ──────────────────────────────────────────────────────────
async function createAgent() {
    setupError.textContent = "";
    const name = document.getElementById("agentName").value.trim();
    const persona = document.getElementById("agentPersona").value.trim();
    if (!name || !persona) { setupError.textContent = "Agent Name and Role are required."; return; }

    createAgentBtn.disabled = true;
    createAgentBtn.textContent = "Creating…";

    try {
        const config = {
            name, persona,
            company: document.getElementById("agentCompany").value.trim(),
            location: document.getElementById("agentLocation").value.trim(),
            offer: document.getElementById("agentOffer").value.trim(),
            custom_prompt: document.getElementById("agentCustomPrompt").value.trim(),
        };
        const res = await fetch("/configure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config) });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();

        for (const f of pendingFiles) await uploadFile(f, false);
        enterMainApp(data.agent);
    } catch (err) {
        setupError.textContent = `Error: ${err.message}`;
        createAgentBtn.disabled = false;
        createAgentBtn.textContent = "Create Agent →";
    }
}

function enterMainApp(agent) {
    headerAgentName.textContent = agent.name || "Agent";
    setupScreen.style.animation = "fade-out 0.35s ease forwards";
    setTimeout(() => {
        setupScreen.classList.add("hidden");
        mainApp.classList.remove("hidden");
        connectWS();
        refreshSources();
    }, 350);
}

reconfigBtn.addEventListener("click", async () => {
    if (ws) { ws.close(); ws = null; }
    stopRecording();
    stopBargeMonitor();
    mainApp.classList.add("hidden");
    setupScreen.classList.remove("hidden");
    setupScreen.style.animation = "fade-in 0.35s ease";
    createAgentBtn.disabled = false;
    createAgentBtn.textContent = "Update Agent →";
    await loadSavedAgents();
});

// ═══════════════════════════════════════════════════════════════
// WEBSOCKET
// ═══════════════════════════════════════════════════════════════

function connectWS() {
    ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => setStatus("idle", "Ready");
    ws.onmessage = e => {
        if (e.data instanceof ArrayBuffer) { enqueueAudio(new Int16Array(e.data)); return; }
        handleMessage(JSON.parse(e.data));
    };
    ws.onclose = () => {
        if (!mainApp.classList.contains("hidden")) {
            setStatus("connecting", "Reconnecting…");
            setTimeout(connectWS, 2000);
        }
    };
    ws.onerror = () => ws.close();
}

function send(obj) { if (ws?.readyState === 1) ws.send(JSON.stringify(obj)); }
function sendBin(ab) { if (ws?.readyState === 1) ws.send(ab); }

function handleMessage(msg) {
    switch (msg.type) {
        case "status":
            setStatus(msg.status, msg.message);
            isSpeaking = (msg.status === "speaking");
            bargeHint.classList.toggle("hidden", !isSpeaking);
            break;
        case "transcript":
            addBubble("user", msg.text, msg.lang);
            conversationLog.push({ role: "user", text: msg.text, lang: msg.lang, time: timestamp() });
            break;
        case "response":
            addBubble("agent", msg.text);
            conversationLog.push({ role: "agent", text: msg.text, time: timestamp() });
            break;
        case "cost": updateCost(msg); break;
        case "barge_in": clearAudioQueue(); break;  // immediately silence agent
        case "error": setStatus("idle", `⚠ ${msg.message}`); break;
    }
}

// ═══════════════════════════════════════════════════════════════
// STATUS + CONVERSATION
// ═══════════════════════════════════════════════════════════════

function setStatus(status, message) {
    statusDot.className = `status-dot ${status}`;
    statusText.textContent = message || status;
    const hints = {
        idle: "Click the mic and start speaking.",
        recording: "Listening… pause 1.5s to send.",
        transcribing: "Transcribing your speech…",
        thinking: "Thinking…", speaking: "Speaking…", processing: "Processing…",
    };
    micHint.textContent = hints[status] || "";
    micBtn.classList.toggle("recording", status === "recording");
    micLabel.textContent = status === "recording" ? "Listening…" : "Click to Talk";
}

function addBubble(role, text, lang) {
    document.getElementById("convPlaceholder")?.remove();
    const wrap = document.createElement("div"); wrap.className = `bubble ${role}`;
    const label = document.createElement("div"); label.className = "bubble-label";
    label.textContent = role === "user"
        ? (lang ? `You · ${lang}` : "You")
        : headerAgentName.textContent;
    const body = document.createElement("div"); body.className = "bubble-body";
    body.textContent = text;
    wrap.append(label, body);
    conversation.appendChild(wrap);
    wrap.scrollIntoView({ behavior: "smooth", block: "end" });
}

function updateCost(c) {
    costSttProvider.textContent = `${c.stt_provider.toUpperCase()} · ${c.detected_lang || ""}`;
    costStt.textContent = `$${c.stt_cost.toFixed(5)}`;
    costLlmTokens.textContent = `${c.llm_tokens.prompt}p + ${c.llm_tokens.completion}c`;
    costLlm.textContent = `$${c.llm_cost.toFixed(5)}`;
    costTtsChars.textContent = `${c.tts_provider || "TTS"} · ${c.tts_chars} chars`;
    costTts.textContent = `$${c.tts_cost.toFixed(5)}`;
    costTurnTotal.textContent = `$${c.turn_total.toFixed(5)}`;
    costSessionTotal.textContent = `$${c.session_total.toFixed(5)}`;
}

// ═══════════════════════════════════════════════════════════════
// MIC / RECORDING
// ═══════════════════════════════════════════════════════════════

micBtn.addEventListener("click", async () => {
    if (recording) stopRecording(); else await startRecording();
});

resetBtn.addEventListener("click", () => {
    send({ command: "reset" });
    conversation.innerHTML = `<div class="conv-placeholder" id="convPlaceholder"><span>Your conversation will appear here</span></div>`;
    conversationLog = [];
});

downloadBtn.addEventListener("click", downloadConversation);

async function startRecording() {
    try { mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch { alert("Microphone access denied."); return; }

    audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
    analyser = audioCtx.createAnalyser(); analyser.fftSize = 512;
    const src = audioCtx.createMediaStreamSource(mediaStream);
    src.connect(analyser);

    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    src.connect(processor); processor.connect(audioCtx.destination);

    processor.onaudioprocess = e => {
        if (!recording) return;
        const f32 = e.inputBuffer.getChannelData(0);
        sendBin(f32ToI16(f32).buffer);
        const rms = Math.sqrt(f32.reduce((s, v) => s + v * v, 0) / f32.length);
        if (rms < SILENCE_RMS) {
            if (!silenceTimer) silenceTimer = setTimeout(() => { if (recording) stopRecording(); }, SILENCE_TTL);
        } else { clearTimeout(silenceTimer); silenceTimer = null; }
    };

    send({ command: "start_recording" });
    recording = true;
    drawVisualizer();

    // Start always-on barge-in monitor using same stream
    startBargeMonitor(mediaStream);
}

function stopRecording() {
    recording = false;
    clearTimeout(silenceTimer); silenceTimer = null;
    processor?.disconnect(); analyser?.disconnect();
    mediaStream?.getTracks().forEach(t => t.stop());
    audioCtx?.close();
    processor = analyser = mediaStream = audioCtx = null;
    cancelAnimationFrame(animFrame); clearCanvas();
    send({ command: "stop_recording" });
    micLabel.textContent = "Click to Talk";
}

// ═══════════════════════════════════════════════════════════════
// BARGE-IN: always-on background voice monitor
// ═══════════════════════════════════════════════════════════════

async function startBargeMonitor(existingStream) {
    // Reuse the existing mic stream — no second permission prompt needed
    stopBargeMonitor();
    try {
        bargeCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
        const src = bargeCtx.createMediaStreamSource(existingStream);
        bargeProcessor = bargeCtx.createScriptProcessor(2048, 1, 1);
        src.connect(bargeProcessor);
        bargeProcessor.connect(bargeCtx.destination);

        bargeProcessor.onaudioprocess = e => {
            if (!isSpeaking) return;   // only fire while agent is speaking
            const f32 = e.inputBuffer.getChannelData(0);
            const rms = Math.sqrt(f32.reduce((s, v) => s + v * v, 0) / f32.length);
            if (rms > BARGE_RMS) {
                triggerBargeIn();
            }
        };
    } catch (err) { console.warn("Barge-in monitor failed:", err); }
}

function stopBargeMonitor() {
    bargeProcessor?.disconnect();
    bargeCtx?.close();
    bargeProcessor = bargeCtx = null;
}

function triggerBargeIn() {
    isSpeaking = false;
    bargeHint.classList.add("hidden");
    clearAudioQueue();
    send({ command: "barge_in" });
    // Start recording immediately
    recording = true;
    send({ command: "start_recording" });
    setStatus("recording", "Listening…");
}

// ═══════════════════════════════════════════════════════════════
// AUDIO PLAYBACK
// ═══════════════════════════════════════════════════════════════

function f32ToI16(f32) {
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) { const c = Math.max(-1, Math.min(1, f32[i])); i16[i] = c < 0 ? c * 0x8000 : c * 0x7FFF; }
    return i16;
}

function enqueueAudio(i16) {
    audioQueue.push(i16);
    isSpeaking = true;   // mark speaking eagerly so barge-in works immediately
    bargeHint.classList.remove("hidden");
    if (!isPlaying) drainQueue();
}

function clearAudioQueue() {
    audioQueue = [];
    isPlaying = false;
    isSpeaking = false;
    bargeHint.classList.add("hidden");
}

function drainQueue() {
    // Always play whatever is in the queue — don't gate on isSpeaking
    if (!audioQueue.length) {
        isPlaying = false;
        isSpeaking = false;
        bargeHint.classList.add("hidden");
        return;
    }
    isPlaying = true;
    const i16 = audioQueue.shift();
    const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
    const buf = ctx.createBuffer(1, i16.length, SAMPLE_RATE);
    const ch = buf.getChannelData(0);
    for (let k = 0; k < i16.length; k++) ch[k] = i16[k] / 32768;
    const src = ctx.createBufferSource();
    src.buffer = buf; src.connect(ctx.destination); src.start();
    src.onended = () => { ctx.close(); drainQueue(); };
}

// ═══════════════════════════════════════════════════════════════
// VISUALIZER
// ═══════════════════════════════════════════════════════════════

function drawVisualizer() {
    if (!analyser) return;
    const W = canvas.width, H = canvas.height, cx = W / 2, cy = H / 2, r = 80;
    const data = new Uint8Array(analyser.frequencyBinCount);
    function draw() {
        animFrame = requestAnimationFrame(draw);
        analyser.getByteFrequencyData(data);
        ctx2d.clearRect(0, 0, W, H);
        for (let i = 0; i < 64; i++) {
            const angle = (i / 64) * Math.PI * 2 - Math.PI / 2;
            const v = data[Math.floor((i / 64) * data.length)] / 255;
            const len = 8 + v * 42;
            const x1 = cx + Math.cos(angle) * r, y1 = cy + Math.sin(angle) * r;
            const x2 = cx + Math.cos(angle) * (r + len), y2 = cy + Math.sin(angle) * (r + len);
            const g = ctx2d.createLinearGradient(x1, y1, x2, y2);
            g.addColorStop(0, "rgba(124,106,255,0.7)"); g.addColorStop(1, "rgba(167,139,250,0)");
            ctx2d.beginPath(); ctx2d.strokeStyle = g; ctx2d.lineWidth = 2.5;
            ctx2d.moveTo(x1, y1); ctx2d.lineTo(x2, y2); ctx2d.stroke();
        }
        const avg = data.slice(0, 16).reduce((a, b) => a + b, 0) / 16 / 255;
        ctx2d.beginPath(); ctx2d.arc(cx, cy, r - 1 + avg * 6, 0, Math.PI * 2);
        ctx2d.strokeStyle = `rgba(124,106,255,${0.2 + avg * 0.5})`; ctx2d.lineWidth = 1.5; ctx2d.stroke();
    }
    draw();
}
function clearCanvas() { ctx2d.clearRect(0, 0, canvas.width, canvas.height); }

// ═══════════════════════════════════════════════════════════════
// KNOWLEDGE PANEL
// ═══════════════════════════════════════════════════════════════

mainDropZone.addEventListener("dragover", e => { e.preventDefault(); mainDropZone.classList.add("drag-over"); });
mainDropZone.addEventListener("dragleave", () => mainDropZone.classList.remove("drag-over"));
mainDropZone.addEventListener("drop", async e => {
    e.preventDefault(); mainDropZone.classList.remove("drag-over");
    for (const f of e.dataTransfer.files) await uploadFile(f);
});
mainFileInput.addEventListener("change", async () => {
    for (const f of mainFileInput.files) await uploadFile(f);
    mainFileInput.value = "";
});

async function uploadFile(file, toast = true) {
    const fd = new FormData(); fd.append("file", file);
    try {
        const res = await fetch("/upload", { method: "POST", body: fd });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || JSON.stringify(d));
        if (toast) showToast(`✓ ${file.name} — ${d.chunks_added} chunks`);
        renderSourceList(d.all_sources);
    } catch (err) { if (toast) showToast(`✗ ${err.message}`, true); }
}

async function deleteSource(name) {
    const res = await fetch(`/source/${encodeURIComponent(name)}`, { method: "DELETE" });
    const d = await res.json();
    showToast(`🗑 "${name}" removed`);
    renderSourceList(d.all_sources);
}

async function refreshSources() {
    const d = await fetch("/agent-status").then(r => r.json());
    renderSourceList(d.rag_sources || []);
}

function renderSourceList(sources) {
    if (!sources.length) { sourceList.innerHTML = `<div class="source-empty">No documents indexed yet</div>`; return; }
    sourceList.innerHTML = sources.map(s => `
    <div class="source-item">
      <span class="source-name" title="${s}">📄 ${s}</span>
      <button class="source-del" onclick="deleteSource('${s.replace(/'/g, "\\'")}')">🗑</button>
    </div>`).join("");
}

function showToast(msg, err = false) {
    uploadToast.textContent = msg;
    uploadToast.className = `upload-toast${err ? " error" : ""}`;
    uploadToast.classList.remove("hidden");
    setTimeout(() => uploadToast.classList.add("hidden"), 4000);
}

// ═══════════════════════════════════════════════════════════════
// CONVERSATION DOWNLOAD
// ═══════════════════════════════════════════════════════════════

function timestamp() { return new Date().toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" }); }

function downloadConversation() {
    if (!conversationLog.length) { alert("No conversation to download yet."); return; }
    const agentName = headerAgentName.textContent;
    const lines = [
        `Voice Agent V2 — Conversation Export`,
        `Agent: ${agentName}`,
        `Date: ${new Date().toLocaleString("en-IN")}`,
        `${"─".repeat(50)}`,
        "",
        ...conversationLog.map(m => {
            const who = m.role === "user"
                ? `You${m.lang ? ` (${m.lang})` : ""}  [${m.time}]`
                : `${agentName}  [${m.time}]`;
            return `${who}\n${m.text}\n`;
        }),
        `${"─".repeat(50)}`,
        `Exported at ${new Date().toISOString()}`,
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `conversation-${agentName.toLowerCase().replace(/\s+/g, "-")}-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
}

// ═══════════════════════════════════════════════════════════════
// BOOT
// ═══════════════════════════════════════════════════════════════

(async () => {
    await loadSavedAgents();
    try {
        const d = await fetch("/agent-status").then(r => r.json());
        if (d.configured) {
            // Pre-fill form for reconfigure
            document.getElementById("agentName").value = d.name || "";
            document.getElementById("agentPersona").value = d.persona || "";
            document.getElementById("agentCompany").value = d.company || "";
            document.getElementById("agentLocation").value = d.location || "";
            document.getElementById("agentOffer").value = d.offer || "";
            // Skip setup → go to main app
            enterMainApp(d);
            refreshSources();
        }
    } catch { }
})();
