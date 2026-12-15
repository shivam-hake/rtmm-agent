"""Caption-ahead: describe keyframes with the VLM in the background, before anyone asks.

A hosted VLM's time to first token (hundreds of ms for an image prompt) is the largest term in
time-to-first-audio-byte. But the camera usually changes *before* the user asks about it, so the
expensive "look at the image" step can run as soon as the visual buffer commits a keyframe, off
the critical path. At answer time a fast text model reads the stored descriptions instead of
pixels (see ``Response``), and its time to first token is a fraction of the VLM's.

Cost control (free tiers are rate-limited):
* a new keyframe that looks like an already-described one reuses its description (no API call);
* at most one request is in flight; the newest keyframe is described first (LIFO), older ones
  only when the describer is idle, and the backlog is capped;
* failures and rate limits leave the keyframe undescribed: the turn then falls back to the VLM
  with images, so a missing description costs latency, never correctness.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections import deque

from ..llm.providers import CAPTION_PROMPT, CAPTION_REQUEST, RateLimited
from .features import novelty
from .keyframes import Keyframe

log = logging.getLogger(__name__)


class SceneDescriber:
    MAX_BACKLOG = 4
    TIMEOUT_S = 15.0

    def __init__(self, settings, vlm):
        self.s = settings
        self.vlm = vlm
        self.last: Keyframe | None = None                # newest described keyframe
        self.stack: list[Keyframe] = []                  # waiting, newest last
        self.busy: Keyframe | None = None                # being described right now
        self.futures: dict[int, asyncio.Future] = {}     # keyframe id -> resolves when settled
        self.followers: dict[int, list[Keyframe]] = {}   # look-alikes waiting for a description
        self.leader: dict[int, int] = {}                 # follower id -> id actually being described
        self.busy_since = 0.0
        self.stats = {"keyframes": 0, "described": 0, "reused": 0, "dropped": 0, "failed": 0,
                      "rate_limited": 0, "on_demand": 0}
        self.latency_ms: deque[float] = deque(maxlen=200)
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="describer")

    # ------------------------------------------------------------------ intake (event loop)
    def on_keyframe(self, kf: Keyframe) -> None:
        self.stats["keyframes"] += 1
        thr = self.s.caption_reuse_novelty
        if self.last is not None and novelty(kf.feats, self.last.feats) < thr:
            self._copy(self.last, kf)
            self.stats["reused"] += 1
            return
        for other in ([self.busy] if self.busy else []) + self.stack:
            if novelty(kf.feats, other.feats) < thr:      # same view is already being described
                self.followers.setdefault(other.id, []).append(kf)
                self.futures[kf.id] = self.futures[other.id]
                self.leader[kf.id] = other.id
                self.stats["reused"] += 1
                return
        self.futures[kf.id] = asyncio.get_running_loop().create_future()
        if len(self.futures) > 256:            # forget settled entries of long-gone keyframes
            for k in [k for k, f in self.futures.items() if f.done()][:128]:
                del self.futures[k]
                self.leader.pop(k, None)
        self.stack.append(kf)
        while len(self.stack) > self.MAX_BACKLOG:
            old = self.stack.pop(0)
            self._settle(old, False)
            self.stats["dropped"] += 1
        self._wake.set()

    # ------------------------------------------------------------------ answer-time query
    async def ensure(self, frames: list[Keyframe], timeout_ms: float) -> bool:
        """True if every frame has a description, waiting up to ``timeout_ms`` for in-flight ones."""
        missing = [k for k in frames if not k.caption]
        if not missing:
            return True
        for k in missing:
            if k.id not in self.futures:       # e.g. the live frame: describe it now (or reuse a look-alike)
                self.stats["on_demand"] += 1
                self.on_keyframe(k)
        missing = [k for k in missing if not k.caption]
        if not missing:
            return True
        futs = [self.futures[k.id] for k in missing]
        if max(self.expected_remaining_ms(k) for k in missing) > timeout_ms:
            return False                       # cannot make it: fall back now instead of waiting
        await asyncio.wait(set(futs), timeout=timeout_ms / 1000)   # never cancels the futures
        return all(k.caption for k in missing)

    def typical_ms(self) -> float:
        xs = sorted(self.latency_ms)
        return xs[len(xs) // 2] if xs else 800.0

    def expected_remaining_ms(self, kf: Keyframe) -> float:
        """Rough time until ``kf`` is described (0 if done, inf if it never will be)."""
        if kf.caption:
            return 0.0
        lid = self.leader.get(kf.id, kf.id)
        fut = self.futures.get(lid)
        if fut is None or fut.done():
            return float("inf")
        typ = self.typical_ms()
        busy_left = 0.0
        if self.busy is not None:
            busy_left = max(0.0, typ - (time.perf_counter() - self.busy_since) * 1000)
            if self.busy.id == lid:
                return busy_left
        ids = [k.id for k in self.stack]
        if lid in ids:                          # stack is LIFO: newest is described next
            return busy_left + typ * (len(ids) - ids.index(lid))
        return float("inf")

    # ------------------------------------------------------------------ worker
    async def _run(self) -> None:
        while True:
            if not self.stack:
                self._wake.clear()
                await self._wake.wait()
                continue
            kf = self.busy = self.stack.pop()            # newest first
            t0 = self.busy_since = time.perf_counter()
            ok = False
            try:
                text = await asyncio.wait_for(self._describe(kf), self.TIMEOUT_S)
                if text:
                    kf.caption, kf.caption_of = text, kf.id
                    if self.last is None or kf.capture_ms >= self.last.capture_ms:
                        self.last = kf
                    self.stats["described"] += 1
                    self.latency_ms.append((time.perf_counter() - t0) * 1000)
                    ok = True
            except asyncio.CancelledError:
                raise
            except RateLimited as e:
                self.stats["rate_limited"] += 1
                await asyncio.sleep(min(e.wait_s, 5.0))
            except Exception as e:
                self.stats["failed"] += 1
                log.warning("describing keyframe %d failed: %r", kf.id, e)
            finally:
                self.busy = None
            self._settle(kf, ok)

    async def _describe(self, kf: Keyframe) -> str:
        msgs = [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(kf.model_jpeg).decode()}},
            {"type": "text", "text": CAPTION_REQUEST}]}]
        parts = [t async for t in self.vlm.stream(CAPTION_PROMPT, msgs, max_tokens=self.s.caption_max_tokens,
                                                  speak_errors=False)]
        return " ".join("".join(parts).split())

    def _settle(self, kf: Keyframe, ok: bool) -> None:
        for f in self.followers.pop(kf.id, []):
            if ok:
                self._copy(kf, f)
        fut = self.futures.get(kf.id)
        if fut is not None and not fut.done():
            fut.set_result(ok)

    @staticmethod
    def _copy(src: Keyframe, dst: Keyframe) -> None:
        dst.caption, dst.caption_of = src.caption, src.caption_of

    def close(self) -> None:
        self._task.cancel()
