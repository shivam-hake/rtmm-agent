# Wire protocol

One WebSocket per session (`/ws`). **Binary frames carry media, text frames carry JSON.**
Per-message deflate is disabled (PCM/JPEG do not compress, and deflate adds latency).

## Handshake

```
client → {"type":"hello", "sample_rate":16000, "client":"web", "session_id": <optional, to resume>}
server → {"type":"hello_ack", "session_id":"…", "resumed":false, "server_ms":…,
          "vad":"silero", "asr":"moonshine-tiny", "vlm":"grounded", "tts":"piper:…", "tts_sample_rate":16000,
          "config":{"endpoint_ms":256, "provisional_ms":96, "speculative":true, "max_frames":3, "token_budget":1100}}
server → {"type":"ping","t":<server wall ms>}      client → {"type":"pong","t":<echo>,"client_ms":<client wall ms>}
```

Ping/pong repeats every second; the server keeps the clock offset from the lowest-RTT exchange
so client capture timestamps can be mapped onto the server clock (used for TTFAB accounting).
Re-sending a known `session_id` after a disconnect restores conversation memory (auto-reconnect).

## Binary frames

| Dir | Header (little-endian) | Payload |
|---|---|---|
| C→S `AUDIO_IN` | `<B I d>` type=`0x01`, seq u32, capture_ts_ms f64 (client clock, start of frame) | PCM16 mono 16 kHz, 20 ms (320 samples) |
| C→S `VIDEO_IN` | `<B I d>` type=`0x02`, seq u32, capture_ts_ms f64 | JPEG (any size; client sends ~640×480 q0.7 at 2–10 fps) |
| S→C `AUDIO_OUT` | `<B I I I>` type=`0x11`, gen u32, seq u32, sample_rate u32 | PCM16 mono, 40 ms frames |

Sequence numbers let the server count gaps/reordering (`audio_seq_gaps`, `video_seq_gaps` in `stats`).
`gen` is the response generation. **After `{"type":"cancel","gen":g}` the client drops every
`AUDIO_OUT` with `gen ≤ g`**: cancellation is idempotent even for frames already in flight.

## Client → server JSON

| type | fields | meaning |
|---|---|---|
| `pong` | `t`, `client_ms` | clock sync |
| `playback` | `gen`, `played_ms`, `ended` | playback progress (drives the server's lead limiter and "what the user actually heard") |
| `text` | `text` | typed user turn (same pipeline, no endpointing) |
| `stop` | – | stop button: cancel the current answer |
| `reset` | – | clear conversation memory |
| `client_bargein` | `gen`, `duck_ms` | telemetry: client locally ducked playback on its own VAD |
| `asr_hint` | `text` | benchmark only: ground-truth text for `RTA_ASR=oracle` |

## Server → client JSON

| type | fields |
|---|---|
| `vad` | `state`: `speech` \| `pause` (provisional, speculation may start) \| `resume` \| `end` |
| `transcript` | `text`, `final` (partials every ~160 ms while speaking) |
| `response_start` | `gen`, `turn`, `speculative`, `speech_end_ms` (client clock → client-side TTFAB) |
| `assistant_text` | `gen`, `text` (one per TTS chunk, sent with that chunk's audio) |
| `metrics` | `turn`: per-turn latency breakdown (see below), sent at first audio |
| `response_end` | `gen`, `text`, `tts_ms[]` |
| `cancel` | `gen`, `reason` (`barge_in`\|`new_turn`\|`client_stop`), `onset_ms`, `detect_ms` — **priority lane, overtakes queued audio** |
| `keyframe` | `id`, `novelty`, `reason`, `thumb` (base64 JPEG 96 px) |
| `stats` | session counters, vision stats, VAD/vision per-frame cost |
| `error` | `message` (and `gen` when tied to a response) |

### `metrics.turn`

```
server_ttfab_ms            speech end (capture clock, mapped to server) → first audio frame handed to the socket
endpoint_wait_ms           speech end → endpoint decision
pipeline_start_rel_end_ms  response pipeline start relative to speech end (negative = started speculatively)
asr_finalize_ms            ASR time at the endpoint (≈0 when the provisional result is reused)
llm_ttft_ms, first_chunk_ms  VLM request → first token / first speakable chunk
tts_first_ms               synthesis time of the first chunk
gate_open_rel_end_ms       when a speculative response was allowed to emit audio
frames, image_tokens, naive_image_tokens, select_ms, speculative, transcript, clock_offset_ms
```
