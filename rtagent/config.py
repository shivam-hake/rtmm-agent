"""Runtime configuration.

Every field can be overridden by an environment variable named ``RTA_<FIELD>``
(upper-case), e.g. ``RTA_VLM=anthropic`` or ``RTA_VAD_ENDPOINT_SILENCE_MS=300``.
Defaults are tuned for the sub-500 ms TTFAB target (see REPORT.md, section 4).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cast(value: str, typ: type):
    if typ is bool:
        return value.strip().lower() in ("1", "true", "yes", "on")
    return typ(value)


@dataclass(frozen=True)
class Settings:
    # ---------------------------------------------------------------- transport
    host: str = "0.0.0.0"
    port: int = 8000
    sample_rate: int = 16000          # mic PCM16 mono sample rate expected from clients
    audio_queue_frames: int = 500     # ~10 s of 20 ms frames before drop-oldest kicks in
    video_queue_frames: int = 2       # vision ingest queue (drop-oldest: never block audio)
    heartbeat_s: float = 2.0
    session_resume_s: float = 300.0   # conversation memory kept for reconnects

    # ---------------------------------------------------------------- VAD / endpointing
    vad_backend: str = "auto"         # silero | energy | auto (silero if model present)
    vad_threshold: float = 0.5
    vad_neg_threshold: float = 0.35
    vad_min_speech_ms: int = 96       # confirm speech after 3 x 32 ms frames
    vad_provisional_silence_ms: int = 96    # speculative turn start (ASR + VLM + TTS begin here)
    vad_endpoint_silence_ms: int = 256      # commit end-of-utterance
    vad_endpoint_extended_ms: int = 640     # used when the partial transcript looks unfinished
    vad_preroll_ms: int = 640
    bargein_min_speech_ms: int = 64   # 2 frames: faster trigger while the agent is talking
    # Residual-echo gate (double-talk detector): while the agent is talking, a mic frame can only
    # count as user speech if it is louder than the agent's own voice level minus this margin.
    # -20 dB assumes >= 20 dB echo return loss (browser AEC / headset); 0 disables the gate.
    bargein_echo_margin_db: float = -20.0
    dump_utterances: bool = False      # save every utterance the server heard to runs/utterances/*.wav
    speculative: bool = True

    # ---------------------------------------------------------------- vision
    vision_novelty_threshold: float = 0.6
    vision_settle_ms: int = 400
    vision_min_keyframe_interval_ms: int = 350
    vision_heartbeat_s: float = 6.0
    vision_buffer_size: int = 24
    vision_max_frames_per_turn: int = 3
    vision_token_budget: int = 1100
    vision_target_long_side: int = 512
    vision_skip_nonvisual: bool = True    # no frames for conversation-only questions (llm/intent.py)
    vision_jpeg_quality: int = 80
    vision_lookback_s: float = 12.0

    # ---------------------------------------------------------------- providers
    asr: str = "auto"                 # moonshine | zipformer | oracle | auto
    vlm: str = "grounded"             # anthropic | groq | openai (any compatible API) | ollama | grounded
    tts: str = "auto"                 # piper | synth | auto
    tts_threads: int = 4
    models_dir: str = str(ROOT / "models")

    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "low"     # lowest-latency effort level for voice turns
    anthropic_fast: bool = False      # speed="fast" (premium pricing, ~2.5x output tok/s)
    anthropic_fallbacks: bool = True  # server-side refusal fallbacks
    llm_max_tokens: int = 400
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5vl:3b"
    # OpenAI-compatible chat API (RTA_VLM=groq or openai). Key: GROQ_API_KEY / OPENAI_API_KEY
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "qwen/qwen3.8-27b"   # image-capable on Groq's free tier (Dec 2026)

    grounded_ttft_ms: float = 0.0     # optional injected TTFT for the offline grounded VLM
    grounded_token_ms: float = 12.0   # inter-token delay of the offline grounded VLM

    # ---------------------------------------------------------------- response pipeline
    tts_first_min_words: int = 3
    tts_first_max_words: int = 5
    tts_min_words: int = 6
    tts_max_words: int = 24
    tts_frame_ms: int = 40            # egress audio frame size
    max_audio_lead_ms: int = 1500     # how far ahead of real-time playback we let audio run
    max_history_turns: int = 8

    # ---------------------------------------------------------------- telemetry
    runs_dir: str = str(ROOT / "runs")
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = {}
        for f in fields(cls):
            env = os.getenv(f"RTA_{f.name.upper()}")
            if env not in (None, ""):
                typ = type(getattr(cls, f.name))
                values[f.name] = _cast(env, typ)
        values.update(overrides)
        return cls(**values)

    def with_(self, **kw) -> "Settings":
        return replace(self, **kw)
