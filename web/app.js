// Browser client: mic + camera -> WebSocket; streamed TTS playback; barge-in; live metrics HUD.
"use strict";

const $ = (id) => document.getElementById(id);
const AUDIO_IN = 1, VIDEO_IN = 2, AUDIO_OUT = 0x11;
const st = {
  ws: null, sessionId: localStorage.getItem("rta_session") || null, retry: 0, running: false,
  capCtx: null, playCtx: null, playNode: null, ttsRate: 16000,
  aseq: 0, vseq: 0, cancelledGen: 0, curGen: 0, firstAudio: {}, turnInfo: {},
  speaking: false, ducked: false, duckTimer: null, noiseDb: -60, loudRun: 0,
  ttfab: [], bargein: [], videoTimer: null, lastSent: 0, bytesUp: 0,
};

function header(type, seq, ts, payloadBytes) {
  const buf = new ArrayBuffer(13 + payloadBytes);
  const dv = new DataView(buf);
  dv.setUint8(0, type); dv.setUint32(1, seq >>> 0, true); dv.setFloat64(5, ts, true);
  return buf;
}

function log(role, text, cls = "") {
  const div = document.createElement("div");
  div.className = `msg ${role} ${cls}`;
  div.textContent = text;
  $("chat").appendChild(div);
  $("chat").scrollTop = 1e9;
  return div;
}

function pill(id, text, cls) { const p = $(id); p.textContent = text; p.className = `pill ${cls || ""}`; }

function pct(a, q) {
  if (!a.length) return "–";
  const s = [...a].sort((x, y) => x - y);
  return Math.round(s[Math.min(s.length - 1, Math.floor((q / 100) * s.length))]);
}

function renderStats() {
  $("ttfab-last").textContent = st.ttfab.length ? Math.round(st.ttfab.at(-1)) : "–";
  $("ttfab-p50").textContent = pct(st.ttfab, 50);
  $("ttfab-p95").textContent = pct(st.ttfab, 95);
  $("barge-last").textContent = st.bargein.length ? Math.round(st.bargein.at(-1)) : "–";
  const spark = $("spark"); const ctx = spark.getContext("2d");
  ctx.clearRect(0, 0, spark.width, spark.height);
  const data = st.ttfab.slice(-40); const max = Math.max(800, ...data);
  ctx.strokeStyle = "#f59e0b55"; ctx.beginPath();
  const y500 = spark.height - (500 / max) * spark.height; ctx.moveTo(0, y500); ctx.lineTo(spark.width, y500); ctx.stroke();
  data.forEach((v, i) => {
    const w = spark.width / 40, h = (v / max) * spark.height;
    ctx.fillStyle = v < 500 ? "#22c55e" : "#ef4444";
    ctx.fillRect(i * w + 1, spark.height - h, w - 2, h);
  });
}

function renderBreakdown(t) {
  const rows = [
    ["endpoint wait", t.endpoint_wait_ms], ["ASR finalize", t.asr_finalize_ms],
    ["pipeline start (rel. end)", t.pipeline_start_rel_end_ms], ["LLM TTFT", t.llm_ttft_ms],
    ["first text chunk", t.first_chunk_ms], ["TTS first chunk", t.tts_first_ms],
    ["server TTFAB", t.server_ttfab_ms],
  ];
  $("breakdown").innerHTML = rows.map(([k, v]) =>
    `<tr><td>${k}</td><td>${v == null ? "–" : Math.round(v) + " ms"}</td>` +
    `<td><div class="bar" style="width:${Math.max(0, Math.min(100, (v || 0) / 6))}%"></div></td></tr>`).join("") +
    `<tr><td>frames / image tokens</td><td colspan=2>${t.frames} / ${t.image_tokens} (naive: ${t.naive_image_tokens})</td></tr>` +
    `<tr><td>speculative start</td><td colspan=2>${t.speculative ? "hit" : "no"}</td></tr>`;
}

// ------------------------------------------------------------------ WebSocket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  st.ws = ws;
  pill("conn", "connecting…", "warn");
  ws.onopen = () => {
    st.retry = 0;
    ws.send(JSON.stringify({ type: "hello", session_id: st.sessionId, sample_rate: 16000, client: "web" }));
  };
  ws.onclose = () => {
    pill("conn", "disconnected", "bad");
    if (!st.running) return;
    const delay = Math.min(4000, 250 * 2 ** st.retry++);
    setTimeout(connect, delay);   // auto-reconnect; server restores conversation memory
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onAudio(e.data));
}

function send(obj) { if (st.ws && st.ws.readyState === 1) st.ws.send(JSON.stringify(obj)); }

let assistantDiv = null, userDiv = null;
function onJson(m) {
  switch (m.type) {
    case "hello_ack":
      st.sessionId = m.session_id; localStorage.setItem("rta_session", m.session_id);
      st.ttsRate = m.tts_sample_rate; ensurePlayback();
      pill("conn", m.resumed ? "connected (resumed)" : "connected", "ok");
      $("engines").textContent = `VAD ${m.vad} · ASR ${m.asr} · VLM ${m.vlm} · TTS ${m.tts}`;
      break;
    case "ping": send({ type: "pong", t: m.t, client_ms: Date.now() }); break;
    case "vad":
      pill("vad", m.state === "speech" || m.state === "resume" ? "user speaking" : m.state, m.state === "speech" ? "ok" : "");
      if (m.state === "speech") { userDiv = null; }
      break;
    case "transcript":
      if (!userDiv) userDiv = log("user", "");
      userDiv.textContent = m.text; userDiv.classList.toggle("partial", !m.final);
      if (m.final) userDiv = null;
      break;
    case "response_start":
      st.curGen = m.gen; st.turnInfo[m.gen] = m; assistantDiv = log("assistant", "");
      pill("agent", "thinking", "warn");
      break;
    case "assistant_text":
      if (m.gen === st.curGen && assistantDiv) assistantDiv.textContent += (assistantDiv.textContent ? " " : "") + m.text;
      break;
    case "response_end":
      st.playNode && st.playNode.port.postMessage({ type: "eos" });
      break;
    case "cancel":
      st.cancelledGen = Math.max(st.cancelledGen, m.gen);
      st.playNode && st.playNode.port.postMessage({ type: "flush" });
      unduck();
      if (assistantDiv) assistantDiv.classList.add("interrupted");
      if (m.onset_ms) { st.bargein.push(Date.now() - m.onset_ms); renderStats(); }
      pill("agent", "interrupted", "bad");
      break;
    case "metrics":
      renderBreakdown(m.turn);
      break;
    case "keyframe": {
      const img = new Image(); img.src = "data:image/jpeg;base64," + m.thumb;
      img.title = `#${m.id} ${m.reason} novelty ${m.novelty}`;
      $("keyframes").prepend(img);
      while ($("keyframes").children.length > 12) $("keyframes").lastChild.remove();
      break;
    }
    case "stats": {
      const v = m.vision;
      $("vstats").textContent = `frames ${v.received} · keyframes ${v.keyframes} (${(100 * v.keyframes / Math.max(1, v.received)).toFixed(1)}% kept) · ` +
        `vision ${m.vision_ms_p50 ?? "–"} ms/frame · VAD ${m.vad_us_p50 ?? "–"} µs/frame · RTT ${m.rtt_ms ? m.rtt_ms.toFixed(1) : "–"} ms · ` +
        `spec ${m.session.spec_hits}/${m.session.spec_started} · barge-ins ${m.session.bargeins}`;
      break;
    }
    case "error": log("system", "⚠ " + m.message); break;
  }
}

function onAudio(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== AUDIO_OUT) return;
  const gen = dv.getUint32(1, true);
  if (gen <= st.cancelledGen) return;            // stale audio of a cancelled response
  if (!st.firstAudio[gen]) {
    st.firstAudio[gen] = Date.now();
    const info = st.turnInfo[gen];
    if (info && info.speech_end_ms) { st.ttfab.push(Date.now() - info.speech_end_ms); renderStats(); }
    pill("agent", "speaking", "ok");
  }
  // header is 13 bytes, so the PCM starts at an odd offset: copy before viewing as int16
  const pcm = new Int16Array(buf.slice(13));
  const f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  st.playNode.port.postMessage({ type: "push", gen, samples: f }, [f.buffer]);
  st.speaking = true;
}

// ------------------------------------------------------------------ audio
async function ensurePlayback() {
  if (st.playCtx && st.playCtx.sampleRate === st.ttsRate) return;
  st.playCtx = new AudioContext({ sampleRate: st.ttsRate, latencyHint: "interactive" });
  await st.playCtx.audioWorklet.addModule("/static/worklets.js");
  st.playNode = new AudioWorkletNode(st.playCtx, "playback-processor");
  st.playNode.connect(st.playCtx.destination);
  st.playNode.port.onmessage = (e) => {
    const m = e.data;
    const played_ms = (m.played / st.ttsRate) * 1000;
    if (m.type === "progress") send({ type: "playback", gen: m.gen, played_ms });
    if (m.type === "ended") { st.speaking = false; send({ type: "playback", gen: m.gen, played_ms, ended: true }); pill("agent", "listening", ""); }
  };
}

function duck() {
  if (st.ducked || !st.speaking || !$("localduck").checked) return;
  st.ducked = true;
  st.playNode.port.postMessage({ type: "duck", on: true });
  send({ type: "client_bargein", gen: st.curGen, duck_ms: Date.now() });
  st.duckTimer = setTimeout(unduck, 600);   // false alarm if the server doesn't confirm
}
function unduck() {
  clearTimeout(st.duckTimer);
  if (st.ducked) { st.ducked = false; st.playNode.port.postMessage({ type: "duck", on: false }); }
}

async function startMedia() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    video: { width: 640, height: 480, frameRate: 15 },
  });
  $("video").srcObject = stream;
  st.capCtx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
  await st.capCtx.audioWorklet.addModule("/static/worklets.js");
  const src = st.capCtx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(st.capCtx, "capture-processor");
  src.connect(node);
  node.port.onmessage = (e) => {
    const { pcm, rms, t } = e.data;
    // capture wall-clock of the *end* of this frame
    const ts = Date.now() - (st.capCtx.currentTime - t) * 1000;
    if (st.ws && st.ws.readyState === 1) {
      const buf = header(AUDIO_IN, st.aseq++, ts - 20, pcm.byteLength);
      new Uint8Array(buf, 13).set(new Uint8Array(pcm));
      st.ws.send(buf);
    }
    // optimistic local barge-in: duck playback the instant the user is clearly louder than the floor
    const db = 20 * Math.log10(rms + 1e-7);
    if (db < st.noiseDb) st.noiseDb = 0.9 * st.noiseDb + 0.1 * db; else st.noiseDb += 0.002 * (db - st.noiseDb);
    st.loudRun = db > st.noiseDb + 18 ? st.loudRun + 1 : 0;
    if (st.loudRun >= 3) duck();
  };
  startVideo();
}

function startVideo() {
  const canvas = document.createElement("canvas"); canvas.width = 640; canvas.height = 480;
  const ctx = canvas.getContext("2d");
  clearInterval(st.videoTimer);
  const fps = +$("fps").value;
  st.videoTimer = setInterval(() => {
    const ws = st.ws;
    if (!ws || ws.readyState !== 1) return;
    if (ws.bufferedAmount > 256 * 1024) return;   // back-pressure: never queue video behind audio
    ctx.drawImage($("video"), 0, 0, 640, 480);
    const ts = Date.now();
    canvas.toBlob(async (blob) => {
      const jpg = new Uint8Array(await blob.arrayBuffer());
      const buf = header(VIDEO_IN, st.vseq++, ts, jpg.byteLength);
      new Uint8Array(buf, 13).set(jpg);
      ws.send(buf);
    }, "image/jpeg", 0.7);
  }, 1000 / fps);
}

$("start").onclick = async () => {
  if (st.running) return;
  st.running = true;
  $("start").disabled = true;
  connect();
  try {
    await startMedia();
    pill("agent", "listening", "");
  } catch (err) {
    // no camera/mic (permission denied, no device, insecure origin): typed questions still work
    log("assistant", `Microphone/camera unavailable (${err.name}). Allow access and reload, ` +
        "or type a question below.", "partial");
    pill("agent", "text only", "warn");
  }
};
$("fps").onchange = () => st.running && startVideo();
$("reset").onclick = () => { send({ type: "reset" }); $("chat").innerHTML = ""; };
$("textform").onsubmit = (e) => {
  e.preventDefault();
  const t = $("textin").value.trim(); if (!t) return;
  userDiv = log("user", t);   // the server echoes the final transcript into this bubble
  send({ type: "text", text: t }); $("textin").value = "";
};
renderStats();
