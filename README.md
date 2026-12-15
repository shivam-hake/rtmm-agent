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

## Results (laptop, i7-10750H + GTX 1650 Ti, on AC power)

| Rubric item | Target | Measured | Notes |
|---|---|---|---|
| TTFAB, end of speech → first audio byte at client (offline stack) | < 500 ms | **p50 298 ms · p95 323 ms · max 329 ms**; 40/40 turns < 500 ms | real-time client, Silero + Moonshine + grounded VLM stand-in + Piper; CPU only |
| **TTFAB with real models**: Claude Haiku 5.5 describes the camera in the background, local `qwen2.5:1.5b` answers on the GPU | < 500 ms | **p50 315 ms**; questions about the current view: **p50 308 ms, 31/35 < 500 ms** (server side p50 274 ms, p90 399 ms); **97.5 %** correct | a question asked while the scene is changing waits for the new description (0.8–1.2 s). See *Real models under 500 ms* below |
| … with a hosted VLM's time to first token = 150 ms | < 500 ms | p50 416 ms · max 461 ms; 20/20 < 500 ms | `RTA_GROUNDED_TTFT_MS=150` |
| … with time to first token = 300 ms | < 500 ms | p50 557 ms; 3/20 < 500 ms | the budget leaves ≈ 200 ms for the VLM |
| … with a real hosted VLM (Groq free tier, `qwen/qwen3.8-27b`) | < 500 ms | p50 952 ms · max 1 682 ms; 10/10 answered, **90 %** correct | measured; Groq's 540–1 380 ms time to first token dominates |
| … Groq-only caption-ahead (`qwen3.8-27b` describes, `allam-2-7b` answers), free tier | < 500 ms | p50 **595 ms** · max 746 ms (vision-only on the same day and code: p50 789 ms · max 1 472 ms); 0/20 < 500 ms; 75 % correct | measured; the remaining gap is the hosted text model's ~290 ms time to first token. 17/20 turns took the fast route |
| … with a real local VLM (Ollama `moondream`, GTX 1650 Ti 4 GB) | < 500 ms | p50 4.1 s, max 7.2 s; 0/5 < 500 ms, 5/10 turns over the 10 s wait | measured; the GPU's 3.6–6.9 s time to first token dominates |
| Barge-in: user speech onset → cancel at client | < 150 ms | **p50 89 ms · p95 106 ms · max 111 ms**; 20/20 < 150 ms | 0 stale audio frames after cancel; follow-up answered 20/20 |
| False barge-ins (loud clicks / noise / hum, ± agent echo) | 0 | **0 / 12** | residual-echo gate; it was 6/12 before the gate was added |
| Visual-verbal accuracy | – | **100 %** (40/40) offline; **97.5 %** (39/40) with the real models; incl. "what was before?", scene change mid-question and conversation memory | ASR word error rate 0 % offline on this run |
| Visual buffer | – | keeps **6.8 %** of frames, **98.8 %** scene-change recall, **777** image tokens/turn vs 22 891 for all frames; "what was before?" 100 % vs 70 % for uniform 1 fps | |
| VAD | – | Silero frame F1 0.92–0.94 from clean to 5 dB SNR pink noise; 0 premature end-of-turns | energy VAD collapses below 10 dB SNR |

Speculation saves ~80 ms at p50 even when the model's time to first token is zero: the response
starts at the first silent 32 ms frame if the transcript so far reads as a complete request. All
numbers are measured on AC power; on battery this laptop throttles and the same code measured up to
2× slower. Full tables and charts: [docs/RESULTS.md](docs/RESULTS.md).

Demo videos (scripted live sessions recorded through the real server, with the actual user and
agent audio): [demo/demo.mp4](demo/demo.mp4) uses the offline stack; [demo/demo_real_models.mp4](demo/demo_real_models.mp4)
uses Claude Haiku + local `qwen2.5:1.5b`. In the second one, two of seven answers are wrong (a
"what was before?" that picked a frame from mid-transition, and a misquoted earlier question), and
one barge-in took 151 ms; it is kept as recorded.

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

### Real models under 500 ms: caption-ahead + a local answer model

A vision model spends most of its time to first token reading the image (Groq `qwen3.8-27b`:
~140 ms on text, 500–1 400 ms with an image; Claude Haiku 5.5 / Opus 5.5: 500–690 ms from this
machine). So the image work is moved off the reply path:

1. **Describe ahead.** Every new keyframe is described by a VLM **in the background**, as soon as
   the visual buffer commits it. Its speed does not matter here, so a cheap model is enough.
2. **Answer from the descriptions** with a small **local** text model on the GPU: no network, no
   rate limit, no per-turn cost. A view that is not described yet waits for its description;
   the VLM with images is the fallback if describing fails.
3. **Pre-read.** When the user starts talking, the local model reads the conversation plus the
   latest description, so at the end of the question only the question itself is new (Ollama
   keeps the prefix cached). Measured: the model's first token 181 → **85 ms** (median).

The recommended setup (Claude Haiku 5.5 describes, under $0.0001 per image; `qwen2.5:1.5b` answers):

```
ollama pull qwen2.5:1.5b
```

`.env` in the project folder (git-ignored; keys never go in the shell history or git):

```
ANTHROPIC_API_KEY=<key from platform.claude.com/keys/api-keys>
RTA_VLM=anthropic
RTA_ANTHROPIC_MODEL=claude-haiku-5-5
RTA_ANSWER_LLM=ollama
RTA_ANSWER_MODEL=qwen2.5:1.5b
```

Measured on a GTX 1650 Ti laptop **on AC power** (profile `hybrid-haiku-describe-qwen1.5b-answer`,
40 turns): TTFAB **p50 315 ms**; for questions about a view that is on camera, **p50 308 ms,
31/35 under 500 ms** (server side p50 274 ms, p90 399 ms); **97.5 %** correct. A question asked while
the scene changes waits for the new view's description (0.8–1.2 s). On battery power the
same laptop throttles CPU and GPU and the median rose to ~730 ms. `RTA_ANSWER_LLM=groq` (free
tier) also works, but its text models took ~300 ms to the first token from here (p50 595 ms end to end).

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
