# rtmm-agent — real-time multimodal voice agent

Talk to it while it watches your webcam. It streams mic audio and camera frames over a
WebSocket, keeps only the visual information that matters, answers with streamed speech
**in well under 500 ms after you stop talking**, and stops talking **within ~110 ms** when you
interrupt it.

* Fully local CPU stack by default (no GPU, no API key): Silero VAD · Moonshine-base ASR ·
  grounded scene-reasoning VLM stand-in · Piper TTS.
* Swap in **Claude** (`RTA_VLM=anthropic`) or any **Ollama** vision model (`RTA_VLM=ollama`) with one
  environment variable.
* Every number below is reproducible with one command (`make bench`), measured by a
  real-time client that speaks with a different TTS voice, watches a synthetic camera,
  and plays the agent's audio in real time.

## Results (laptop CPU, 12 logical cores, no GPU)

| Rubric item | Target | Measured | Notes |
|---|---|---|---|
| TTFAB, end of speech → first audio byte at client | < 500 ms | **p50 318 ms · p95 367 ms · max 418 ms**; 40/40 turns < 500 ms | real-time client, Silero + Moonshine + grounded VLM + Piper |
| … with a hosted VLM's time to first token = 150 ms | < 500 ms | p50 416 ms · max 461 ms; 20/20 < 500 ms | `RTA_GROUNDED_TTFT_MS=150` |
| … with time to first token = 300 ms | < 500 ms | p50 557 ms; 3/20 < 500 ms | the budget leaves ≈ 200 ms for the VLM |
| … with a real hosted VLM (Groq free tier, `qwen/qwen3.8-27b`) | < 500 ms | p50 952 ms · max 1 682 ms; 10/10 answered, **90 %** correct | measured; Groq's 540–1 380 ms time to first token dominates |
| … same, **caption-ahead** (Groq `qwen3.8-27b` describes keyframes in the background, `allam-2-7b` answers from the descriptions) | < 500 ms | p50 **595 ms** · max 746 ms (vision-only on the same day and code: p50 789 ms · max 1 472 ms); 0/20 < 500 ms; 75 % correct | measured; the remaining gap is the hosted text model's ~290 ms time to first token. 17/20 turns took the fast route |
| … with a real local VLM (Ollama `moondream`, GTX 1650 Ti 4 GB) | < 500 ms | p50 4.1 s, max 7.2 s; 0/5 < 500 ms, 5/10 turns over the 10 s wait | measured; the GPU's 3.6–6.9 s time to first token dominates |
| Barge-in: user speech onset → cancel at client | < 150 ms | **p50 95 ms · p95 123 ms · max 124 ms**; 20/20 < 150 ms | 0 stale audio frames after cancel; follow-up answered 20/20 |
| False barge-ins (loud clicks / noise / hum, ± agent echo) | 0 | **0 / 12** | residual-echo gate; it was 6/12 before the gate was added |
| Visual-verbal accuracy | – | **100 %** (40/40), incl. "what was before?", scene change mid-question and conversation memory | ASR word error rate 2.2 % on this run |
| Visual buffer | – | keeps **6.8 %** of frames, **98.8 %** scene-change recall, **777** image tokens/turn vs 22 891 for all frames; "what was before?" 100 % vs 70 % for uniform 1 fps | |
| VAD | – | Silero frame F1 0.92–0.94 from clean to 5 dB SNR pink noise; 0 premature end-of-turns | energy VAD collapses below 10 dB SNR |

Speculation (starting the response at the 96 ms provisional pause) saves ~80 ms at p50 even when the
VLM's time to first token is zero (p50 386 ms without it, ~310 ms with it). Full tables and charts:
[docs/RESULTS.md](docs/RESULTS.md). Demo video: [demo/demo.mp4](demo/demo.mp4) (a scripted live
session recorded through the real server, with the actual user and agent audio).

![TTFAB per turn](docs/img/ttfab_local.png)


## Quick start

**Windows (PowerShell)**
```powershell
.\scripts\setup.ps1
```
```powershell
.\.venv\Scripts\python.exe -m rtagent
```

**Linux / macOS**
```bash
bash scripts/setup.sh && .venv/bin/python -m rtagent
```

**Docker**
```bash
docker compose up --build          # http://localhost:8000
docker compose run --rm bench      # tests + full benchmark inside the image
```

Then open <http://localhost:8000>, allow camera + microphone, and talk. The page shows live
transcripts, the agent's state, per-turn TTFAB with a stage breakdown, the keyframes the visual
buffer kept, and session counters. Use headphones (the browser's echo cancellation is on, but
open speakers can still trigger barge-in).

Setup downloads ~200 MB of models into `./models` (override with `RTA_MODELS_DIR`). On Windows,
keep the checkout in a short path such as `C:\src\rtmm-agent`: some model archives have long
file names and hit the 260-character path limit.

### Use Claude as the vision-language model

```powershell
ant auth login   # or set ANTHROPIC_API_KEY
```
```powershell
$env:RTA_VLM = "anthropic"; .\.venv\Scripts\python.exe -m rtagent
```

The Claude backend streams `claude-opus-5-5` with `effort: low` (shortest time to first token
for short spoken answers), prompt caching on the conversation prefix, and server-side refusal
fallbacks (`fallbacks: "default"`) so a declined request is retried on a fallback model instead of
going silent. `RTA_ANTHROPIC_FAST=1` enables fast mode (higher output speed at premium pricing).
Only the selected frames (≤3, ≤1100 image tokens) are sent with each turn.

### Use Groq's free tier (or any OpenAI-compatible API)

```powershell
$env:GROQ_API_KEY = "<key from console.groq.com>"; $env:RTA_VLM = "groq"; .\.venv\Scripts\python.exe -m rtagent
```

The free tier allows ~7 000 input tokens per minute and charges a fixed ~1 800 tokens per image
whatever its resolution, so expect about three camera questions per minute. Use
`RTA_VISION_MAX_FRAMES_PER_TURN=1` and `RTA_SPECULATIVE=0` (a discarded speculative request still
costs tokens). When the limit is hit, the agent retries waits ≤ 2.5 s and otherwise says how long to wait. `RTA_VLM=openai` with
`RTA_OPENAI_BASE_URL` / `RTA_OPENAI_MODEL` targets any other compatible service.

### Caption-ahead: take the VLM's image latency off the reply path

A hosted VLM spends most of its time to first token reading the image (Groq `qwen3.8-27b`: ~140 ms
on text, 500–1 400 ms with an image). With `RTA_ANSWER_LLM` set, every new keyframe is described by
the VLM **in the background** as soon as it is committed, and a turn whose frames are already
described is answered by a fast **text** model from those descriptions. A view that is not
described yet (the scene changed while you were asking) falls back to the VLM with images. Put
the key in a `.env` file in the project folder (git-ignored) rather than in your shell history:

```
GROQ_API_KEY=<key from console.groq.com>
RTA_VLM=groq
RTA_ANSWER_LLM=groq
RTA_ANSWER_MODEL=allam-2-7b
```

Measured on Groq's free tier: TTFAB p50 789 → **595 ms** and max 1 472 → **746 ms**. That is not yet
under 500 ms, because the text model's own time to first token was ~290 ms. Background
descriptions use the VLM's token budget, so on the free tier a fallback turn can be rate-limited.

### Use a local open-weights VLM

```bash
ollama pull qwen2.5vl:3b
RTA_VLM=ollama python -m rtagent
```

## How it works

```
mic 20 ms PCM ─┐                     ┌─ Silero VAD (inline) ─ provisional pause 96 ms ─┐
               ├─ WebSocket ingress ─┤                                                  ├─ turn loop ─ Response TaskGroup ─ Egress ─ WebSocket ─ playback
camera JPEG ───┘                     └─ vision worker: novelty → keyframes ─ visual buffer ┘   (speculative VLM → chunker → TTS, gated)
```

* **Ingestion & VAD (Phase 1)** — binary frames with sequence numbers and capture timestamps,
  Silero v5 with hysteresis and a min-speech guard, clock sync by ping/pong, auto-reconnect with
  session resume, drop-oldest video backpressure on both ends.
* **Visual buffering (Phase 2)** — ~1.4 ms/frame features; changed-area novelty with a settle
  window keeps ~7 % of frames as keyframes while catching ~99 % of scene changes; each turn sends
  the current view + the previous distinct view (+ diverse extras) under a token budget, so
  "what did you see before?" works at ~3 % of the token cost of sending every frame.
* **Pipelined inference (Phase 3)** — the response starts *speculatively* at a 96 ms provisional
  pause, streams VLM tokens into a speech chunker whose first chunk is 3–5 words, and synthesises
  chunk *n+1* while chunk *n* is being sent; audio is gated until the 256 ms endpoint confirms the
  transcript.
* **Barge-in (Phase 4)** — while the agent speaks, VAD enters barge-in mode; speech onset cancels
  the response task group, purges queued audio, and sends a priority `cancel` that overtakes any
  audio frame; the client drops frames of cancelled generations. A residual-echo gate keeps the
  agent's own voice from interrupting itself. Memory keeps only the words the user actually heard.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · wire format: [docs/PROTOCOL.md](docs/PROTOCOL.md) ·
design report: [REPORT.md](REPORT.md) · full benchmark tables: [docs/RESULTS.md](docs/RESULTS.md).

## Reproduce the numbers

```bash
make test       # 16 unit + 2 end-to-end tests (~30 s)
make bench      # full benchmark matrix (~35 min on a laptop CPU) -> bench/results/*, docs/RESULTS.md, docs/img/*
make demo       # scripted live session -> demo/demo.mp4 (+ demo/demo_events.json)
```

Single suites: `python -m bench.run --profile mine --suites dialogue --turns 20`
(`--url ws://host:8000/ws` benchmarks an already running server, e.g. with `RTA_VLM=anthropic`).

| Suite | What it measures |
|---|---|
| `dialogue` | TTFAB per turn (client-side: end of the user's speech → first agent audio byte), server stage breakdown, answer correctness against the scene ground truth, multi-turn memory, "before/after" visual questions, scene change mid-utterance |
| `bargein` | user interrupts a long answer: speech onset → `cancel` received, → audio stopped, stale frames after cancel, follow-up answered correctly |
| `false_bargein` | loud (−12 dBFS) clicks/keyboard transients, white-noise bursts and mains hum while the agent speaks, with and without a −30 dB echo of the agent's own voice: must *not* interrupt |
| `vad` (offline) | frame-level precision/recall/F1, onset and endpoint delay: clean + white, pink, hum and clicks noise at 5–20 dB SNR, Silero vs energy VAD |
| `vision` (offline) | keyframe rate, scene-change recall, image tokens per turn and QA accuracy vs uniform-1 fps, latest-frame-only and all-frames baselines |

Every session also writes JSONL telemetry to `runs/` and exposes Prometheus metrics at
`/metrics`, JSON at `/stats`, and liveness at `/healthz`.

## Configuration

Every field of [`rtagent/config.py`](rtagent/config.py) can be set as `RTA_<FIELD>`; see
[.env.example](.env.example). The most useful:

| Variable | Default | |
|---|---|---|
| `RTA_VLM` | `grounded` | `grounded` · `anthropic` · `ollama` |
| `RTA_ASR` | `auto` | `moonshine` · `zipformer` · `oracle` |
| `RTA_VAD_BACKEND` | `auto` | `silero` · `energy` |
| `RTA_VAD_PROVISIONAL_SILENCE_MS` / `RTA_VAD_ENDPOINT_SILENCE_MS` | 96 / 256 | speculation trigger / end of turn |
| `RTA_SPECULATIVE` | 1 | start the response at the provisional pause |
| `RTA_VISION_MAX_FRAMES_PER_TURN` / `RTA_VISION_TOKEN_BUDGET` | 3 / 1100 | image context per turn |
| `RTA_BARGEIN_ECHO_MARGIN_DB` | −20 | residual-echo gate (0 disables) |
| `RTA_GROUNDED_TTFT_MS` | 0 | emulate a hosted VLM's time to first token |

## Repository layout

```
rtagent/            server
  server.py           FastAPI app, /ws handshake, health/metrics, session registry
  session.py          per-connection orchestration: turn loop, speculation, barge-in, reporting
  audio/              VAD (Silero / energy) + state machine, perception (framing, ASR scheduling)
  asr.py tts.py       ASR / TTS engines (sherpa-onnx)
  vision/             frame features, keyframe selector, visual buffer, worker
  llm/                VLM providers (Claude, Ollama, grounded) + scene analyser
  pipeline/           speech chunker, pipelined Response
  transport/egress.py single-writer egress with priority lane and lead limiter
  memory.py metrics.py events.py protocol.py config.py
web/                browser client (AudioWorklets, camera, UI)
bench/              real-time benchmark client, synthetic media, scenarios, offline suites, report
scripts/            setup, model download, benchmark matrix, demo recorder
tests/              unit + end-to-end tests
docs/               architecture, protocol, results (+ charts)
```

## Limitations

* The default `grounded` VLM is a deterministic stand-in that reads the synthetic test scenes
  (colours, shapes, counts, positions); it makes the benchmark fully offline and repeatable but
  it is not a general vision model. Use `anthropic` or `ollama` for real webcams. The
  `vlm-ttft-*` profiles show how TTFAB moves when the model's time to first token is 150/300 ms.
* WebSocket over TCP rather than WebRTC: simpler to deploy and inspect, but head-of-line blocking
  on a lossy network. The protocol already carries sequence numbers and capture timestamps so a
  WebRTC/QUIC transport could replace it without touching the pipeline.
* Echo cancellation relies on the browser's AEC; with open speakers and no AEC, the agent's own
  voice can trigger barge-in (the `false_bargein` suite includes an attenuated echo case).
* Docker (verified on Docker Desktop 29.10 / WSL 2): the image builds (1.6 GB, models baked in),
  all tests pass inside it, the health check turns healthy, and on a warmed-up container the agent
  matches native latency: TTFAB p50 302 ms / max 358 ms (20/20 < 500 ms), barge-in p50 97 ms /
  max 115 ms (20/20 < 150 ms). The first turns after a container start are slower (up to ~1.3 s)
  while the runtimes warm up in the VM.
