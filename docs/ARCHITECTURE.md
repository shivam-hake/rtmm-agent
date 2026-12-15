# Architecture

The server is a single asyncio process per host; each WebSocket connection gets a `Session`
made of **decoupled stages that only talk through queues/events**. Nothing on the ingestion
path ever waits for inference, and nothing on the inference path ever waits for the network.

```mermaid
flowchart LR
  subgraph Client [Browser / bench client]
    MIC[AudioWorklet<br/>20 ms PCM16] --> WS
    CAM[Canvas JPEG<br/>2-10 fps, backpressure] --> WS
    WS((WebSocket)) --> PLAY[Playback worklet<br/>ring buffer, flush on cancel]
  end

  subgraph Ingestion
    WS -->|AUDIO_IN| AP[AudioPerception<br/>Silero VAD inline · state machine<br/>preroll · ASR on worker thread]
    WS -->|VIDEO_IN| VW[VisionWorker<br/>drop-oldest queue · thread pool<br/>features → KeyframeSelector]
  end

  AP -- SpeechStart / Pause / Resume / End --> BUS{{EventBus}}
  VW -- KeyframeAdded --> BUS
  VW --> VB[(VisualBuffer<br/>keyframes + live frame)]

  subgraph Orchestration [Session turn loop]
    BUS --> TL[turn loop<br/>speculation · commit · barge-in]
    MEM[(ConversationMemory)] --- TL
  end

  subgraph Inference [Response = TaskGroup]
    TL --> SEL[select frames<br/>token budget, MMR] --> VLM[VLM stream] --> CH[SpeechChunker] --> TTS[TTS thread] --> GATE[commit gate]
  end

  subgraph Rendering
    GATE --> EG[Egress single writer<br/>control lane > audio lane<br/>lead limiter]
    TL -- cancel priority --> EG
  end
  EG --> WS
```

## Stages

| Stage | Module | Runs on | Never blocks on |
|---|---|---|---|
| Transport ingress | `server.py` `/ws` reader | event loop | inference (it only appends to perception / vision queues) |
| Audio perception | `audio/perception.py`, `audio/vad.py`, `asr.py` | VAD inline (~0.3 ms / 32 ms frame), ASR on a dedicated 1-thread executor | ASR (results are published in order through a queue) |
| Vision | `vision/worker.py`, `features.py`, `keyframes.py` | thread pool; bounded drop-oldest deque | anything – if it falls behind it drops stale frames, never the newest |
| Turn loop | `session.py` | event loop | inference (it starts/cancels `Response` tasks) |
| Response | `pipeline/response.py` | `asyncio.TaskGroup` with a producer (VLM → chunker) and a consumer (TTS → gate → egress) | each other: VLM keeps streaming while TTS synthesises |
| Egress | `transport/egress.py` | one writer task | – the only place that writes to the socket; cancel jumps the queue |
| Telemetry | `metrics.py` | event loop, JSONL append | – |

## Latency path (end of utterance → first audio byte)

```mermaid
sequenceDiagram
  participant U as User / mic
  participant V as VAD state machine
  participant A as ASR (Moonshine)
  participant R as Response (speculative)
  participant T as TTS (Piper)
  participant E as Egress
  U->>V: last voiced frame (t = 0)
  V->>A: provisional pause @ 96 ms silence
  A-->>R: transcript (~55 ms) → start VLM+TTS speculatively, gate closed
  R->>T: first 3-5 word chunk
  T-->>R: PCM (~90 ms)
  V->>R: endpoint @ 256 ms silence → same transcript → commit (open gate)
  R->>E: first 40 ms frame
  E->>U: AUDIO_OUT (TTFAB)
```

* **Speculation.** At 96 ms of silence the turn loop starts the whole response with the
  provisional transcript, but its audio waits behind a commit gate. At the 256 ms endpoint the
  final transcript is compared; on match the gate opens (audio is usually already synthesised), on
  mismatch or if the user resumes, the speculative response is cancelled and its audio dropped.
  This hides ASR + VLM TTFT + first-chunk TTS behind the endpoint wait.
* **Semantic endpointing.** If the provisional transcript ends with a dangling word ("and",
  "the", "what is", …), the endpoint is extended to 640 ms so the agent does not cut the user off.
* **First chunk sizing.** The chunker emits the first chunk at a clause/sentence boundary after
  ≥3 words (≥2 if it is a full sentence) or forces a cut after 5 words; later chunks are 6–24 words
  so prosody stays natural while TTS keeps ahead of playback.
* **Lead limiter.** Egress never sends more than 1.5 s of audio ahead of the client's playback
  position, so a cancel has at most 1.5 s of queued audio to flush client-side and the server
  knows exactly which words the user heard (stored in memory as the interrupted answer).

## Barge-in path

1. The VAD state machine switches to **barge-in mode** while the agent is speaking: the minimum
   speech duration drops from 96 ms to 64 ms so an interruption is confirmed after two Silero frames,
   while hysteresis (speech prob ≥ 0.5 to enter) still rejects short transients.
2. `SpeechStart` → `Session._interrupt`: cancels the `Response` task group (VLM stream closed,
   TTS result discarded), `Egress.drop(gen)` purges queued frames, and a `cancel` JSON is sent on the
   priority lane ahead of any audio.
3. The client flushes its playback ring buffer and ignores any late frame with `gen ≤ cancelled`.
4. The browser client additionally ducks playback locally on its own energy VAD
   (optimistic, reverted if the server does not confirm) – perceived stop time ≈ one audio quantum.
5. Memory records the assistant turn truncated to what was actually played, marked `[interrupted]`.

False barge-ins are handled in two layers. Non-speech transients (clicks, keyboard, noise bursts,
hum) are rejected by the Silero probability + minimum-duration rule. The agent's **own voice leaking
into the mic** is real speech, so the VAD cannot reject it; a residual-echo gate (double-talk
detector) handles it: every chunk the agent is about to play updates a reference loudness
(90th-percentile frame RMS), and while the agent is talking a mic frame counts as candidate speech only if it
is louder than that reference minus the assumed echo return loss (`RTA_BARGEIN_ECHO_MARGIN_DB`, −20 dB).
The VAD still runs on every frame so its recurrent state stays continuous. With browser AEC or a
headset the residual echo is far below the gate, and a user talking over the agent is far above it.
The `false_bargein` benchmark measures both layers (with and without a −30 dB echo path).

## Visual buffering

Every incoming frame costs ~1–2 ms of feature extraction (JPEG draft-mode decode at 160×120,
16×12 colour grid, dHash, histogram, Laplacian sharpness). Novelty against the last keyframe is
the **changed-area fraction** of the grid (illumination-normalised) blended with hash and
histogram distance; a scene change that persists through a 400 ms settle window becomes a
keyframe (the sharpest frame of the window, so motion blur is avoided). Camera noise / flicker /
jitter stays well below the threshold. At answer time `VisualBuffer.select` builds the prompt:

1. **current view** – the live frame if it differs from the last keyframe, else that keyframe;
2. **previous distinct view** – so "what did you see before?" works;
3. MMR-diverse extra keyframes from the utterance window, until `max_frames` (3) or the token budget
   (1100 image tokens; Claude estimates tokens as w·h/750, frames are pre-encoded at 512 px).

Before selection, `llm/intent.py` decides whether the turn needs the camera at all: questions
about the conversation itself ("what did I ask you before?", "thanks") get no frames, but any
word that could refer to the scene keeps them, so visual accuracy cannot drop. On hosted VLMs that
charge ~300–1 800 tokens per image, this removes the image cost of those turns entirely.

Frames are labelled in the prompt by time relative to the end of the user's speech, and images are
sent only with the current turn: history keeps text plus a `[saw N camera frames]` note, so context
grows by tens of tokens per turn rather than thousands.

## Caption-ahead answering (optional, `RTA_ANSWER_LLM`)

```mermaid
flowchart LR
  KF[VisionWorker commits keyframe] --> D[SceneDescriber<br/>VLM describes it in the background<br/>1 in flight, newest first, look-alikes reuse]
  D --> KFB[(keyframe.caption)]
  T[turn starts] --> S[select frames]
  S -->|all selected frames described| TXT[fast text model<br/>descriptions instead of images]
  S -->|current view not described yet| VLM[VLM with images]
```

A hosted VLM's time to first token is mostly image reading, so the image step runs when the scene
changes, not when the user asks. At answer time `Response` asks the describer whether every
selected frame has a description. It waits up to `RTA_CAPTION_WAIT_MS` for one in flight, unless the
describer predicts that it cannot finish in time. Otherwise the turn falls back to the VLM with
images, so a missing description costs latency, never a stale answer.

With a **local** answer model (`RTA_ANSWER_LLM=ollama`), two more steps remove the GPU's own delays:
when the user starts talking the session sends the model the stable part of the next prompt
(history + the latest description as "current view"), which wakes a clocked-down laptop GPU and
leaves the prefix in Ollama's cache, so at the end of the question only the question is new
(first token p50 181 → 85 ms). The text model gets only the current view unless the question
refers to the past, history without frame annotations, and at most three exchanges.

## Backends (pluggable)

| Role | Default (offline, CPU) | Alternatives |
|---|---|---|
| VAD | Silero v5 (ONNX) | energy + spectral-flatness VAD (`RTA_VAD=energy`) |
| ASR | Moonshine-base int8 (sherpa-onnx), run at the provisional pause | Moonshine-tiny (faster, less accurate on real voices), streaming Zipformer, oracle (benchmarks) |
| VLM | `grounded` deterministic scene analyser (no network, TTFT configurable) | **Claude** (`anthropic`, streaming, prompt caching, effort low, optional fast mode, refusal fallbacks), **Ollama** (`ollama`, any local VLM) |
| TTS | Piper `en_US-amy-low` 16 kHz (sherpa-onnx, 4 threads) | formant synthesiser fallback |

All engines are loaded once per process (`Engines`) and shared across sessions; per-session state
(VAD RNN state, ASR stream, memory) is cheap.
