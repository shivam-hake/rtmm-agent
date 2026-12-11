"""Typed events and a non-blocking in-process event bus.

Each subscriber owns its own unbounded queue, so a slow consumer (e.g. the
telemetry writer) can never stall a latency-critical producer (the VAD).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(kw_only=True)
class Event:
    perf: float = field(default_factory=time.perf_counter)
    wall_ms: float = field(default_factory=lambda: time.time() * 1000.0)


# --------------------------------------------------------------------- speech
@dataclass(kw_only=True)
class SpeechStart(Event):
    sample: int                 # audio-timeline index of the first speech sample
    capture_ms: float           # client capture wall-clock of that sample


@dataclass(kw_only=True)
class SpeechPause(Event):
    sample: int                 # first silent sample
    capture_ms: float
    transcript: str             # speculative transcript


@dataclass(kw_only=True)
class SpeechResume(Event):
    sample: int


@dataclass(kw_only=True)
class SpeechEnd(Event):
    sample: int                 # first silent sample == end of utterance
    capture_ms: float           # client capture time of the end of utterance
    start_capture_ms: float
    transcript: str
    detect_ms: float            # server wall-clock when the endpoint was detected
    asr_ms: float               # time spent finalising ASR after the endpoint


@dataclass(kw_only=True)
class Transcript(Event):
    text: str
    final: bool


# --------------------------------------------------------------------- vision
@dataclass(kw_only=True)
class KeyframeAdded(Event):
    frame_id: int
    capture_ms: float
    novelty: float
    reason: str
    thumb_b64: str


# --------------------------------------------------------------------- response
@dataclass(kw_only=True)
class ResponseEvent(Event):
    gen: int
    kind: str                   # started|first_token|first_chunk|first_audio|text|done|cancelled
    data: dict[str, Any] = field(default_factory=dict)


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[tuple[type, ...], asyncio.Queue]] = []

    def subscribe(self, *types: type) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.append((types, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs = [s for s in self._subs if s[1] is not q]

    def publish(self, ev: Event) -> None:
        for types, q in self._subs:
            if not types or isinstance(ev, types):
                q.put_nowait(ev)
