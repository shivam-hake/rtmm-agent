"""Synthetic, *labelled* test media for reproducible benchmarks.

* speech: Piper TTS (or the formant fallback) with exact speech boundaries
* noise : white / pink / hum / transient clicks (keyboard, door) at a given SNR
* video : coloured shapes on a webcam-like background with sensor noise, camera
          jitter, illumination flicker and motion-blurred slide-in transitions;
          every frame carries ground truth (scene id + objects).
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from rtagent.llm.scene import PALETTE

SR = 16000
COLORS = ["red", "green", "blue", "yellow", "orange", "purple"]
SHAPES = ["circle", "square", "triangle"]


# ============================================================================ audio
def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Band-limited FFT resampling (fine for short utterances)."""
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    X = np.fft.rfft(x)
    Y = np.zeros(n_out // 2 + 1, dtype=complex)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, n_out) * (n_out / len(x))


class Voice:
    """The simulated *user*: a different Piper speaker than the agent's voice."""

    def __init__(self, tts):
        self.tts = tts

    @lru_cache(maxsize=256)
    def say(self, text: str) -> np.ndarray:
        """16 kHz int16 speech, trimmed so that sample 0 / -1 are the true on/offset."""
        x = resample(self.tts.synth(text).astype(np.float32), self.tts.sample_rate)
        env = np.convolve(np.abs(x), np.ones(160) / 160, mode="same")
        thr = env.max() * 0.03
        idx = np.nonzero(env > thr)[0]
        x = x[idx[0]: idx[-1] + 1] if idx.size else x
        return x.astype(np.int16)


def speech_mask(x: np.ndarray, frame: int = 512) -> np.ndarray:
    """Frame-level ground truth for clean speech (energy within 35 dB of the peak)."""
    n = len(x) // frame
    f = x[: n * frame].astype(np.float32).reshape(n, frame)
    db = 10 * np.log10(np.mean(f * f, axis=1) + 1e-9)
    return db > db.max() - 35


def noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "pink":
        w = np.fft.rfft(rng.standard_normal(n))
        f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20)
        return np.fft.irfft(w / np.sqrt(f), n)
    if kind == "hum":
        t = np.arange(n) / SR
        return sum(np.sin(2 * np.pi * 50 * k * t) / k for k in range(1, 6)) + 0.3 * rng.standard_normal(n)
    if kind == "clicks":     # keyboard typing / door knocks: sparse broadband transients
        x = 0.02 * rng.standard_normal(n)
        for pos in rng.integers(0, max(1, n - 800), size=max(1, n // 2500)):
            L = int(rng.integers(80, 600))
            x[pos:pos + L] += rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5)) * rng.uniform(3, 8)
        return x
    raise ValueError(kind)


def mix_at_snr(speech: np.ndarray, nz: np.ndarray, snr_db: float, ref_rms: float | None = None) -> np.ndarray:
    s = speech.astype(np.float32)
    ref = ref_rms if ref_rms is not None else np.sqrt(np.mean(s[s != 0] ** 2) + 1e-9)
    nz = nz / (np.sqrt(np.mean(nz ** 2)) + 1e-9) * ref / (10 ** (snr_db / 20))
    return np.clip(s + nz, -32768, 32767).astype(np.int16)


# ============================================================================ video
@dataclass
class ObjSpec:
    color: str
    shape: str
    cx: float
    cy: float
    size: float

    def phrase(self) -> str:
        return f"{self.color} {self.shape}"


@dataclass
class SceneSpec:
    start: float
    end: float
    objects: list[ObjSpec]

    @property
    def label(self) -> list[str]:
        return sorted(o.phrase() for o in self.objects)


@dataclass
class VideoScript:
    scenes: list[SceneSpec]
    fps: float = 5.0
    seed: int = 0
    transition_s: float = 0.3
    flicker: float = 0.05
    jitter_px: int = 3
    noise_sigma: float = 4.0
    duration: float = field(init=False)

    def __post_init__(self):
        self.duration = self.scenes[-1].end

    def scene_at(self, t: float) -> SceneSpec:
        for s in self.scenes:
            if s.start <= t < s.end:
                return s
        return self.scenes[-1]

    def index_at(self, t: float) -> int:
        for i, s in enumerate(self.scenes):
            if s.start <= t < s.end:
                return i
        return len(self.scenes) - 1

    def frame_times(self) -> np.ndarray:
        return np.arange(0, self.duration, 1 / self.fps)


def random_objects(rng: random.Random, n_max: int = 3, avoid: list[str] | None = None) -> list[ObjSpec]:
    while True:
        n = rng.randint(1, n_max)
        objs, xs = [], [0.25, 0.5, 0.75]
        rng.shuffle(xs)
        used = set()
        for i in range(n):
            c = rng.choice([c for c in COLORS if c not in used])
            used.add(c)
            objs.append(ObjSpec(c, rng.choice(SHAPES), xs[i] + rng.uniform(-0.05, 0.05),
                                0.5 + rng.uniform(-0.15, 0.15), rng.uniform(0.16, 0.22)))
        lab = sorted(o.phrase() for o in objs)
        if avoid is None or lab != avoid:
            return objs


def random_script(duration: float, seed: int, fps: float = 5.0, min_scene=1.5, max_scene=5.0,
                  flash_prob=0.2) -> VideoScript:
    rng = random.Random(seed)
    scenes, t, prev = [], 0.0, None
    while t < duration:
        d = rng.uniform(0.6, 0.9) if rng.random() < flash_prob else rng.uniform(min_scene, max_scene)
        objs = random_objects(rng, avoid=prev)
        scenes.append(SceneSpec(t, min(duration, t + d), objs))
        prev = scenes[-1].label
        t += d
    return VideoScript(scenes, fps=fps, seed=seed)


def _draw_obj(d: ImageDraw.ImageDraw, o: ObjSpec, W: int, H: int, dx: float, dy: float, rgb) -> None:
    r = o.size * H / 2
    cx, cy = o.cx * W + dx, o.cy * H + dy
    if o.shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb)
    elif o.shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb)
    else:
        d.polygon([(cx, cy - r), (cx - r * 1.1, cy + r * 0.9), (cx + r * 1.1, cy + r * 0.9)], fill=rgb)


_BG_CACHE: dict = {}


def _background(W: int, H: int) -> np.ndarray:
    if (W, H) not in _BG_CACHE:
        y = np.linspace(0, 1, H)[:, None, None]
        x = np.linspace(0, 1, W)[None, :, None]
        _BG_CACHE[(W, H)] = (165 + 18 * y - 10 * x) * np.ones((1, 1, 3))
    return _BG_CACHE[(W, H)]


def render(script: VideoScript, t: float, W: int = 640, H: int = 480, quality: int = 75) -> bytes:
    rng = np.random.default_rng(int(t * 1000) + script.seed * 7919)
    sc = script.scene_at(t)
    since = t - sc.start
    base = Image.fromarray(_background(W, H).astype(np.uint8))
    d = ImageDraw.Draw(base)
    jx, jy = rng.integers(-script.jitter_px, script.jitter_px + 1, size=2)
    sliding = since < script.transition_s and sc.start > 0
    slide = (1 - since / script.transition_s) * 160 if sliding else 0.0
    for o in sc.objects:
        rgb = tuple(int(c) for c in PALETTE[o.color])
        _draw_obj(d, o, W, H, jx + slide, jy, rgb)
    if sliding:
        base = base.filter(ImageFilter.BoxBlur(4))
    a = np.asarray(base, dtype=np.float32)
    a = a * (1 + rng.uniform(-script.flicker, script.flicker)) + rng.normal(0, script.noise_sigma, a.shape)
    out = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=quality)
    return out.getvalue()


def render_all(script: VideoScript, **kw) -> list[tuple[float, bytes]]:
    return [(float(t), render(script, float(t), **kw)) for t in script.frame_times()]
