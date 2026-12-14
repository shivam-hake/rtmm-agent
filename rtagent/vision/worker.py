"""Vision ingest worker: bounded drop-oldest queue -> thread pool -> keyframe buffer.

Video is the most expensive input and the least latency-critical, so it can never
block audio: if decoding falls behind, the *oldest* queued frame is dropped.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from concurrent.futures import Executor

from ..events import EventBus, KeyframeAdded
from .features import extract
from .keyframes import KeyframeSelector, VisualBuffer


class VisionWorker:
    def __init__(self, settings, bus: EventBus, executor: Executor):
        s = settings
        self.bus = bus
        self.exec = executor
        self.selector = KeyframeSelector(s.vision_novelty_threshold, s.vision_settle_ms,
                                         s.vision_min_keyframe_interval_ms, s.vision_heartbeat_s)
        self.on_keyframe = None
        self.buffer = VisualBuffer(s.vision_buffer_size, s.vision_target_long_side,
                                   s.vision_jpeg_quality, s.vision_lookback_s)
        self.q: deque[tuple[bytes, float]] = deque(maxlen=max(1, s.video_queue_frames))
        self._wake = asyncio.Event()
        self.stats = {"received": 0, "dropped_backpressure": 0, "processed": 0, "keyframes": 0,
                      "bytes_in": 0}
        self.proc_ms: deque[float] = deque(maxlen=1000)
        self._task = asyncio.create_task(self._run(), name="vision-worker")

    def push(self, jpeg: bytes, capture_ms: float) -> None:
        self.stats["received"] += 1
        self.stats["bytes_in"] += len(jpeg)
        if len(self.q) == self.q.maxlen:
            self.stats["dropped_backpressure"] += 1
        self.q.append((jpeg, capture_ms))
        self._wake.set()

    def close(self) -> None:
        self._task.cancel()

    def _process(self, jpeg: bytes, ms: float):
        t0 = time.perf_counter()
        f = extract(jpeg)
        self.buffer.note_frame(jpeg, ms, f)
        c = self.selector.process(jpeg, ms, f)
        kf = None
        if c is not None:
            kf = self.buffer.make_keyframe(c)    # pre-encode for the model, off the turn path
            self.buffer.add(kf)
        return kf, (time.perf_counter() - t0) * 1000

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if not self.q:
                self._wake.clear()
                await self._wake.wait()
                continue
            jpeg, ms = self.q.popleft()
            try:
                kf, dt = await loop.run_in_executor(self.exec, self._process, jpeg, ms)
            except Exception:
                continue   # corrupt JPEG etc.: skip the frame
            self.stats["processed"] += 1
            self.proc_ms.append(dt)
            if kf is not None:
                self.stats["keyframes"] += 1
                if self.on_keyframe is not None:     # caption-ahead hook
                    self.on_keyframe(kf)
                self.bus.publish(KeyframeAdded(frame_id=kf.id, capture_ms=kf.capture_ms,
                                               novelty=round(min(kf.novelty, 99.0), 2),
                                               reason=kf.reason, thumb_b64=kf.thumb_b64))
