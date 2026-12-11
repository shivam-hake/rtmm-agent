"""Wire protocol (WebSocket).

Binary frames carry media, text frames carry JSON control/telemetry.

Client -> server (binary)::

    AUDIO_IN  <B I d>  type=0x01, seq:u32, capture_ts_ms:f64 (client wall clock) + PCM16LE mono 16 kHz
    VIDEO_IN  <B I d>  type=0x02, seq:u32, capture_ts_ms:f64                     + JPEG bytes

Server -> client (binary)::

    AUDIO_OUT <B I I I> type=0x11, gen:u32, seq:u32, sample_rate:u32            + PCM16LE mono

``gen`` is the generation id of the response.  After a ``{"type":"cancel","gen":g}``
message the client must drop every AUDIO_OUT frame whose gen <= g, which makes
cancellation idempotent even if frames were already in flight.

JSON messages are documented in docs/PROTOCOL.md.
"""
from __future__ import annotations

import struct
import time

AUDIO_IN = 0x01
VIDEO_IN = 0x02
AUDIO_OUT = 0x11

_IN = struct.Struct("<BId")
_OUT = struct.Struct("<BIII")
IN_HEADER_BYTES = _IN.size
OUT_HEADER_BYTES = _OUT.size


def now_ms() -> float:
    return time.time() * 1000.0


def pack_audio_in(seq: int, ts_ms: float, pcm: bytes) -> bytes:
    return _IN.pack(AUDIO_IN, seq & 0xFFFFFFFF, ts_ms) + pcm


def pack_video_in(seq: int, ts_ms: float, jpeg: bytes) -> bytes:
    return _IN.pack(VIDEO_IN, seq & 0xFFFFFFFF, ts_ms) + jpeg


def unpack_in(buf: bytes) -> tuple[int, int, float, memoryview]:
    if len(buf) < _IN.size:
        raise ValueError("frame too short")
    kind, seq, ts = _IN.unpack_from(buf, 0)
    if kind not in (AUDIO_IN, VIDEO_IN):
        raise ValueError(f"unknown frame type {kind:#x}")
    return kind, seq, ts, memoryview(buf)[_IN.size:]


def pack_audio_out(gen: int, seq: int, sample_rate: int, pcm: bytes) -> bytes:
    return _OUT.pack(AUDIO_OUT, gen, seq, sample_rate) + pcm


def unpack_audio_out(buf: bytes) -> tuple[int, int, int, memoryview]:
    kind, gen, seq, sr = _OUT.unpack_from(buf, 0)
    if kind != AUDIO_OUT:
        raise ValueError(f"unexpected frame type {kind:#x}")
    return gen, seq, sr, memoryview(buf)[_OUT.size:]
