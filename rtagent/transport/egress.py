"""Egress (rendering side): the single writer of a WebSocket connection.

* Two lanes: control JSON always goes before audio; ``cancel`` jumps the queue.
* Audio is sent faster than real time but never more than ``max_lead_ms`` ahead of
  the estimated playback position, so the client never holds much stale audio
  and the server knows (to ~frame accuracy) what the user actually heard.
* ``drop(gen)`` purges queued audio of a cancelled generation in O(queue).
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from ..protocol import pack_audio_out


@dataclass
class _Play:
    start: float | None = None      # perf time the first frame was written
    sent_ms: float = 0.0
    client_played_ms: float | None = None
    client_ended: bool = False
    seq: int = 0
    first_cb: Callable[[float], None] | None = None


@dataclass
class _Ctrl:
    text: str
    on_sent: Callable[[float], None] | None = None


class Egress:
    def __init__(self, send_text: Callable[[str], Awaitable], send_bytes: Callable[[bytes], Awaitable],
                 max_lead_ms: float = 1500, frame_ms: int = 40):
        self._send_text, self._send_bytes = send_text, send_bytes
        self.max_lead_ms = max_lead_ms
        self.frame_ms = frame_ms
        self.ctrl: deque[_Ctrl] = deque()
        self.audio: deque[tuple[int, int, bytes, float]] = deque()
        self.play: dict[int, _Play] = {}
        self.cancelled_gen = 0
        self._wake = asyncio.Event()
        self.stats = {"audio_bytes": 0, "audio_frames": 0, "ctrl_msgs": 0, "dropped_frames": 0}
        self.closed = False

    # ---------------------------------------------------------------- producers
    def send_json(self, obj: dict, *, priority: bool = False,
                  on_sent: Callable[[float], None] | None = None) -> None:
        c = _Ctrl(json.dumps(obj, separators=(",", ":")), on_sent)
        (self.ctrl.appendleft if priority else self.ctrl.append)(c)
        self._wake.set()

    def on_first_audio(self, gen: int, cb: Callable[[float], None]) -> None:
        self.play.setdefault(gen, _Play()).first_cb = cb

    def send_audio(self, gen: int, sample_rate: int, pcm: np.ndarray) -> float:
        """Queue int16 PCM for ``gen``; returns its duration in ms."""
        if gen <= self.cancelled_gen:
            return 0.0
        n = max(1, int(sample_rate * self.frame_ms / 1000))
        for i in range(0, len(pcm), n):
            part = pcm[i:i + n]
            self.audio.append((gen, sample_rate, part.tobytes(), len(part) * 1000.0 / sample_rate))
        self.play.setdefault(gen, _Play())
        self._wake.set()
        return len(pcm) * 1000.0 / sample_rate

    def drop(self, gen: int) -> int:
        self.cancelled_gen = max(self.cancelled_gen, gen)
        before = len(self.audio)
        self.audio = deque(a for a in self.audio if a[0] > self.cancelled_gen)
        dropped = before - len(self.audio)
        self.stats["dropped_frames"] += dropped
        return dropped

    # ---------------------------------------------------------------- playback model
    def client_progress(self, gen: int, played_ms: float, ended: bool) -> None:
        p = self.play.setdefault(gen, _Play())
        p.client_played_ms = played_ms
        p.client_ended = p.client_ended or ended

    def played_ms(self, gen: int) -> float:
        p = self.play.get(gen)
        if p is None or p.start is None:
            return 0.0
        est = min(p.sent_ms, (time.perf_counter() - p.start) * 1000.0)
        return p.client_played_ms if p.client_played_ms is not None else est

    def playback_active(self, gen: int, slack_ms: float = 250.0) -> bool:
        p = self.play.get(gen)
        if p is None or p.start is None or p.client_ended:
            return False
        return (time.perf_counter() - p.start) * 1000.0 < p.sent_ms + slack_ms

    def pending_audio(self, gen: int) -> bool:
        return any(a[0] == gen for a in self.audio)

    # ---------------------------------------------------------------- writer
    async def run(self) -> None:
        while not self.closed:
            if self.ctrl:
                c = self.ctrl.popleft()
                await self._send_text(c.text)
                self.stats["ctrl_msgs"] += 1
                if c.on_sent:
                    c.on_sent(time.time() * 1000.0)
                continue
            if self.audio:
                gen, sr, data, dur = self.audio[0]
                if gen <= self.cancelled_gen:
                    self.audio.popleft()
                    continue
                p = self.play.setdefault(gen, _Play())
                now = time.perf_counter()
                if p.start is not None:
                    lead = p.sent_ms - (now - p.start) * 1000.0
                    if lead > self.max_lead_ms:
                        self._wake.clear()
                        try:
                            await asyncio.wait_for(self._wake.wait(), (lead - self.max_lead_ms) / 1000.0)
                        except asyncio.TimeoutError:
                            pass
                        continue
                self.audio.popleft()
                await self._send_bytes(pack_audio_out(gen, p.seq, sr, data))
                p.seq += 1
                self.stats["audio_frames"] += 1
                self.stats["audio_bytes"] += len(data)
                if p.start is None:
                    p.start = time.perf_counter()
                    if p.first_cb:
                        p.first_cb(time.time() * 1000.0)
                p.sent_ms += dur
                continue
            self._wake.clear()
            await self._wake.wait()
