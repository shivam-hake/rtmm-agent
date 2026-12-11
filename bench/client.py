"""Headless real-time client used by the end-to-end benchmarks and the demo.

It behaves like the browser: a live microphone (20 ms PCM16 frames, paced to the
wall clock) and camera (JPEG at N fps) stream continuously; assistant audio is
"played" in real time by :class:`SimPlayer`, which can leak back into the mic as
echo.  Speech is injected with :meth:`BenchClient.say`, which reports the exact
wall-clock of the first and last speech sample - the ground truth for TTFAB and
barge-in latency.

Timing convention: frame i covers samples [320 i, 320 (i+1)) and is *sent* once it
has been "captured", i.e. at t0 + 20 (i+1) ms, exactly like a real microphone.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import websockets

from rtagent.protocol import AUDIO_OUT, pack_audio_in, pack_video_in, unpack_audio_out

FRAME = 320
SR = 16000


def now_ms() -> float:
    return time.time() * 1000.0


class SimPlayer:
    """Real-time playback model: 20 ms are consumed per mic tick; flush on cancel."""

    def __init__(self):
        self.q: deque[np.ndarray] = deque()
        self.buffered = 0
        self.gen = 0
        self.played: dict[int, int] = {}
        self.ended: dict[int, float] = {}
        self.eos: set[int] = set()

    def push(self, gen: int, pcm: np.ndarray) -> None:
        if gen != self.gen:
            self.gen = gen
        self.q.append(pcm)
        self.buffered += len(pcm)

    def flush(self) -> None:
        self.q.clear()
        self.buffered = 0

    def pop(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.int16)
        i = 0
        while i < n and self.q:
            c = self.q[0]
            k = min(n - i, len(c))
            out[i:i + k] = c[:k]
            if k == len(c):
                self.q.popleft()
            else:
                self.q[0] = c[k:]
            i += k
        self.buffered -= i
        if i:
            self.played[self.gen] = self.played.get(self.gen, 0) + i
        if self.gen in self.eos and self.buffered <= 0 and self.gen not in self.ended:
            self.ended[self.gen] = now_ms()
        return out


@dataclass
class Utterance:
    samples: np.ndarray
    start_wall: float | None = None
    end_wall: float | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)


class BenchClient:
    def __init__(self, url: str, fps: float = 5.0, echo_db: float | None = None,
                 noise_dbfs: float = -60.0, seed: int = 0):
        self.url = url
        self.fps = fps
        self.echo_gain = None if echo_db is None else 10 ** (echo_db / 20)
        self.noise_rms = 32768 * 10 ** (noise_dbfs / 20)
        self.rng = np.random.default_rng(seed)
        self.player = SimPlayer()
        self.events: list[tuple[float, dict]] = []
        self.first_audio: dict[int, float] = {}
        self.audio_frames: dict[int, int] = {}
        self.cancelled_gen = 0
        self.cancels: list[tuple[float, dict]] = []
        self.stale_after_cancel = 0
        self.utt: Utterance | None = None
        self.video_source: Callable[[float], bytes] | None = None
        self._cond = asyncio.Condition()
        self._tasks: list[asyncio.Task] = []
        self.sample_clock = 0
        self.record = False            # demo recording: mic/playback samples + sent video frames
        self.rec_mic: list[np.ndarray] = []
        self.rec_out: list[np.ndarray] = []
        self.rec_video: list[tuple[float, bytes]] = []

    # --------------------------------------------------------------- lifecycle
    async def __aenter__(self) -> "BenchClient":
        self.ws = await websockets.connect(self.url, max_size=None, compression=None,
                                           ping_interval=None, open_timeout=20)
        await self.ws.send(json.dumps({"type": "hello", "sample_rate": SR, "client": "bench"}))
        self.hello = json.loads(await self.ws.recv())
        self.t0 = time.perf_counter()
        self.t0_wall = now_ms()
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._mic()),
                       asyncio.create_task(self._cam())]
        return self

    async def __aexit__(self, *exc) -> None:
        for t in self._tasks:
            t.cancel()
        await self.ws.close()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    # --------------------------------------------------------------- senders
    async def _mic(self) -> None:
        i = 0
        while True:
            deadline = self.t0 + (i + 1) * FRAME / SR
            delay = deadline - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            frame = (self.rng.standard_normal(FRAME) * self.noise_rms)
            u = self.utt
            if u is not None:
                k = self.sample_clock - u._pos0
                if 0 <= k < len(u.samples):
                    seg = u.samples[k:k + FRAME]
                    frame[:len(seg)] += seg
                    if k == 0:
                        u.start_wall = self.t0_wall + self.sample_clock * 1000 / SR
                    if k + FRAME >= len(u.samples):
                        u.end_wall = self.t0_wall + (self.sample_clock + len(u.samples) - k) * 1000 / SR
                        self.utt = None
                        u.done.set()
            out = self.player.pop(FRAME)
            if self.record:
                self.rec_mic.append(np.clip(frame, -32768, 32767).astype(np.int16))
                self.rec_out.append(out)
            if self.echo_gain:
                frame += out * self.echo_gain
            pcm = np.clip(frame, -32768, 32767).astype("<i2").tobytes()
            ts = self.t0_wall + self.sample_clock * 1000 / SR
            await self.ws.send(pack_audio_in(i, ts, pcm))
            self.sample_clock += FRAME
            i += 1

    async def _cam(self) -> None:
        j = 0
        while True:
            deadline = self.t0 + j / self.fps
            delay = deadline - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if self.video_source is not None:
                t = self.elapsed()
                jpeg = await asyncio.to_thread(self.video_source, t)
                await self.ws.send(pack_video_in(j, now_ms(), jpeg))
                if self.record:
                    self.rec_video.append((now_ms(), jpeg))
            j += 1

    async def _recv(self) -> None:
        async for m in self.ws:
            t = now_ms()
            if isinstance(m, bytes):
                gen, seq, sr, pcm = unpack_audio_out(m)
                if gen <= self.cancelled_gen:
                    self.stale_after_cancel += 1
                    continue
                self.first_audio.setdefault(gen, t)
                self.audio_frames[gen] = self.audio_frames.get(gen, 0) + 1
                self.player.push(gen, np.frombuffer(pcm, dtype="<i2").copy())
                continue
            msg = json.loads(m)
            typ = msg.get("type")
            if typ == "ping":
                await self.ws.send(json.dumps({"type": "pong", "t": msg["t"], "client_ms": now_ms()}))
                continue
            if typ == "cancel":
                self.cancelled_gen = max(self.cancelled_gen, msg["gen"])
                self.player.flush()
                self.cancels.append((t, msg))
            if typ == "response_end":
                self.player.eos.add(msg["gen"])
            self.events.append((t, msg))
            async with self._cond:
                self._cond.notify_all()

    # --------------------------------------------------------------- actions
    async def say(self, samples: np.ndarray, hint: str | None = None) -> Utterance:
        """Inject speech into the live mic stream; returns when it has been fully sent."""
        if hint is not None:
            await self.ws.send(json.dumps({"type": "asr_hint", "text": hint}))
        u = Utterance(samples.astype(np.float32))
        u._pos0 = self.sample_clock + FRAME     # start on the next frame boundary
        self.utt = u
        await u.done.wait()
        return u

    async def wait_for(self, pred: Callable[[float, dict], bool], timeout: float) -> tuple[float, dict] | None:
        end = time.monotonic() + timeout
        seen = 0
        while True:
            for ev in self.events[seen:]:
                if pred(*ev):
                    return ev
            seen = len(self.events)
            left = end - time.monotonic()
            if left <= 0:
                return None
            async with self._cond:
                try:
                    await asyncio.wait_for(self._cond.wait(), left)
                except asyncio.TimeoutError:
                    return None

    async def wait_playback_end(self, gen: int, timeout: float = 30) -> float | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if gen in self.player.ended or gen <= self.cancelled_gen:
                return self.player.ended.get(gen)
            await asyncio.sleep(0.05)
        return None

    def response_text(self, gen: int) -> str:
        for _, m in self.events:
            if m.get("type") == "response_end" and m.get("gen") == gen:
                return m.get("text", "")
        return " ".join(m["text"] for _, m in self.events
                        if m.get("type") == "assistant_text" and m.get("gen") == gen)
