"""Dynamic visual buffering.

Stage 1 - :class:`KeyframeSelector` (per frame, ~1-2 ms): novelty against the last
keyframe (illumination-normalised pixel diff + dHash + colour histogram).  A
change opens a *settle window*; we commit once the view is stable again (or the
window expires, taking the sharpest frame), so we keep a crisp frame of the new
view instead of a motion-blurred transition frame, and drop changes that revert
(a hand passing in front of the camera).

Stage 2 - :class:`VisualBuffer` (per turn, ~0 ms): keyframes are pre-encoded for
the model at commit time, *off the critical path*.  At turn time we pick <= K
frames under a token budget: the current view, then the most novel frames during
the utterance (MMR for diversity), ordered chronologically with relative times.
"""
from __future__ import annotations

import base64
import io
import math
import threading
from collections import deque
from dataclasses import dataclass, field

from PIL import Image

from .features import FrameFeatures, extract, novelty


def image_tokens(w: int, h: int) -> int:
    """Claude vision token estimate (w*h/750); used for budgeting only."""
    return max(1, math.ceil(w * h / 750))


def encode_for_model(jpeg: bytes, long_side: int, quality: int) -> tuple[bytes, tuple[int, int]]:
    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    scale = min(1.0, long_side / max(w, h))
    if scale < 1.0:
        im.draft("RGB", (int(w * scale), int(h * scale)))
        im = im.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    else:
        im = im.convert("RGB")
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, optimize=False)
    return out.getvalue(), im.size


def thumbnail_b64(jpeg: bytes, w: int = 96) -> str:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (w, w))
    im = im.convert("RGB")
    im.thumbnail((w, w))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=60)
    return base64.b64encode(out.getvalue()).decode()


@dataclass
class Commit:
    jpeg: bytes
    capture_ms: float
    feats: FrameFeatures
    novelty: float
    reason: str


class KeyframeSelector:
    STABLE = 0.35   # frame-to-frame novelty under which the view is considered settled

    def __init__(self, threshold=0.6, settle_ms=400, min_interval_ms=350, heartbeat_s=6.0):
        self.threshold = threshold
        self.settle_ms = settle_ms
        self.min_interval_ms = min_interval_ms
        self.heartbeat_ms = heartbeat_s * 1000
        self.last: FrameFeatures | None = None
        self.last_ms = -1e18
        self.prev: FrameFeatures | None = None
        self.pending: list[tuple[bytes, float, FrameFeatures]] = []
        self.pending_start = 0.0
        self.stats = {"frames": 0, "keyframes": 0, "reverted": 0}

    def process(self, jpeg: bytes, ms: float, feats: FrameFeatures | None = None) -> Commit | None:
        f = feats or extract(jpeg)
        self.stats["frames"] += 1
        out: Commit | None = None
        if self.last is None:
            out = self._commit(jpeg, ms, f, float("inf"), "first")
        elif self.pending:
            self.pending.append((jpeg, ms, f))
            stable = self.prev is not None and novelty(f, self.prev) < self.STABLE
            if stable or ms - self.pending_start >= self.settle_ms:
                cj, cms, cf = (jpeg, ms, f) if stable else max(self.pending, key=lambda p: p[2].sharpness)
                nov = novelty(cf, self.last)
                self.pending = []
                if nov >= self.threshold:
                    out = self._commit(cj, cms, cf, nov, "change")
                else:
                    self.stats["reverted"] += 1
        else:
            nov = novelty(f, self.last)
            if nov >= self.threshold and ms - self.last_ms >= self.min_interval_ms:
                if self.settle_ms <= 0:
                    out = self._commit(jpeg, ms, f, nov, "change")
                else:
                    self.pending = [(jpeg, ms, f)]
                    self.pending_start = ms
            elif ms - self.last_ms >= self.heartbeat_ms and nov >= 0.3:
                out = self._commit(jpeg, ms, f, nov, "drift")
        self.prev = f
        return out

    def _commit(self, jpeg, ms, f, nov, reason) -> Commit:
        self.last, self.last_ms = f, ms
        self.stats["keyframes"] += 1
        return Commit(jpeg, ms, f, nov, reason)


@dataclass
class Keyframe:
    id: int
    capture_ms: float
    feats: FrameFeatures
    novelty: float
    reason: str
    model_jpeg: bytes
    model_size: tuple[int, int]
    tokens: int
    thumb_b64: str = ""
    caption: str = ""           # caption-ahead: VLM description, filled in the background
    caption_of: int = 0         # id of the keyframe the description was made from (reuse)


@dataclass
class Selection:
    frames: list[Keyframe] = field(default_factory=list)
    tokens: int = 0
    select_ms: float = 0.0
    naive_tokens: int = 0       # what "send every frame in the window at native res" would cost


class VisualBuffer:
    def __init__(self, size=24, long_side=512, quality=80, lookback_s=12.0):
        self.kfs: deque[Keyframe] = deque(maxlen=size)
        self.long_side, self.quality = long_side, quality
        self.lookback_ms = lookback_s * 1000
        self.latest: tuple[bytes, float, FrameFeatures] | None = None
        self.frame_log: deque[tuple[float, tuple[int, int]]] = deque(maxlen=600)
        self._lock = threading.Lock()
        self._next_id = 1

    def note_frame(self, jpeg: bytes, ms: float, feats: FrameFeatures) -> None:
        with self._lock:
            self.latest = (jpeg, ms, feats)
            self.frame_log.append((ms, feats.size))

    def make_keyframe(self, c: Commit, with_thumb: bool = True) -> Keyframe:
        mj, size = encode_for_model(c.jpeg, self.long_side, self.quality)
        with self._lock:
            kid = self._next_id
            self._next_id += 1
        return Keyframe(kid, c.capture_ms, c.feats, c.novelty, c.reason, mj, size,
                        image_tokens(*size), thumbnail_b64(c.jpeg) if with_thumb else "")

    def add(self, kf: Keyframe) -> None:
        with self._lock:
            self.kfs.append(kf)

    def select(self, utt_start_ms: float, utt_end_ms: float, max_frames: int = 3,
               token_budget: int = 1100, mmr_lambda: float = 0.6) -> Selection:
        import time
        t0 = time.perf_counter()
        with self._lock:
            kfs = [k for k in self.kfs if k.capture_ms >= utt_end_ms - self.lookback_ms]
            latest = self.latest
            log = [s for (ms, s) in self.frame_log if ms >= utt_end_ms - self.lookback_ms]
        sel = Selection(naive_tokens=sum(image_tokens(*s) for s in log))
        if not kfs and latest is None:
            return sel
        # 1) the current view: newest keyframe unless the live frame has moved on
        current: Keyframe
        if latest is not None and (not kfs or novelty(latest[2], kfs[-1].feats) >= 0.5):
            current = self.make_keyframe(Commit(latest[0], latest[1], latest[2], 0.0, "live"),
                                         with_thumb=False)
        else:
            current = kfs[-1]
            kfs = kfs[:-1]
        chosen = [current]
        tokens = current.tokens
        # 2) the most recent *distinct* previous view ("what was that / before?")
        for k in reversed(kfs):
            if novelty(k.feats, current.feats) >= 0.6:
                if len(chosen) < max_frames and tokens + k.tokens <= token_budget:
                    chosen.append(k)
                    tokens += k.tokens
                kfs = [x for x in kfs if x is not k]
                break
        # 3) MMR over remaining keyframes: novelty x temporal relevance - redundancy
        def relevance(k: Keyframe) -> float:
            in_utt = utt_start_ms - 1500 <= k.capture_ms <= utt_end_ms
            rec = math.exp(-(utt_end_ms - k.capture_ms) / 8000.0)
            return min(k.novelty, 4.0) * (1.5 if in_utt else 1.0) * (0.5 + rec)

        pool = list(kfs)
        while pool and len(chosen) < max_frames:
            def mmr(k):
                sim = max(1.0 - min(1.0, novelty(k.feats, c.feats)) for c in chosen)
                return mmr_lambda * relevance(k) - (1 - mmr_lambda) * 4.0 * sim
            best = max(pool, key=mmr)
            pool.remove(best)
            if tokens + best.tokens > token_budget:
                continue
            if max(1.0 - min(1.0, novelty(best.feats, c.feats)) for c in chosen) > 0.85:
                continue  # near-duplicate of something already chosen
            chosen.append(best)
            tokens += best.tokens
        sel.frames = sorted(chosen, key=lambda k: k.capture_ms)
        sel.tokens = tokens
        sel.select_ms = (time.perf_counter() - t0) * 1000
        return sel
