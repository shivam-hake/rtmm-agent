"""Text-to-speech backends: ``synth(text) -> int16 PCM`` (called on a worker thread).

* :class:`PiperTTS` - Piper/VITS voice through sherpa-onnx (real neural TTS, CPU).
* :class:`SynthTTS` - dependency-free formant "voice" (vowel-like harmonics with a
  syllable envelope); duration ~ text length.  Used when no voice model is
  installed and in unit tests; latency numbers obtained with it are labelled.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PiperTTS:
    def __init__(self, model_dir: Path, threads: int = 4, speed: float = 1.0):
        import sherpa_onnx

        onnx = [p for p in model_dir.glob("*.onnx")]
        if not onnx:
            raise FileNotFoundError(f"no .onnx voice in {model_dir}")
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx[0]), lexicon="", tokens=str(model_dir / "tokens.txt"),
                    data_dir=str(model_dir / "espeak-ng-data")),
                provider="cpu", num_threads=threads),
            max_num_sentences=1,
        )
        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self.tts.sample_rate)
        self.speed = speed
        self.name = f"piper:{model_dir.name}"

    def synth(self, text: str) -> np.ndarray:
        audio = self.tts.generate(text, sid=0, speed=self.speed)
        x = np.asarray(audio.samples, dtype=np.float32)
        # Trim Piper's silence padding: leading silence would make the "first audio
        # byte" silent (inflating *perceived* latency); trailing silence adds gaps
        # between streamed chunks.  Keep 15 ms before / 120 ms after the voice.
        idx = np.nonzero(np.abs(x) > 0.02)[0]
        if idx.size:
            sr = self.sample_rate
            x = x[max(0, idx[0] - int(0.015 * sr)): idx[-1] + int(0.12 * sr)]
        return (np.clip(x, -1, 1) * 32767).astype(np.int16)


class SynthTTS:
    name = "synth-formant"

    def __init__(self, sample_rate: int = 16000, ms_per_char: float = 62.0):
        self.sample_rate = sample_rate
        self.ms_per_char = ms_per_char

    def synth(self, text: str) -> np.ndarray:
        sr = self.sample_rate
        n = max(1, int(len(text) * self.ms_per_char / 1000 * sr))
        t = np.arange(n) / sr
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        f0 = 120 + 25 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        voice = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 9))
        syl = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6)) ** 2
        fade = np.minimum(1, np.minimum(t, t[-1] - t) / 0.01 + 1e-3)
        x = 0.25 * voice * syl * fade
        return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def find_piper_voice(models_dir: Path, prefer: str = "vits-piper-en_US-amy-low") -> Path | None:
    cands = sorted(Path(models_dir).glob("vits-piper-*"), key=lambda d: d.name != prefer)
    for d in cands:
        if (d / "tokens.txt").exists() and list(d.glob("*.onnx")):
            return d
    return None


def load_tts(kind: str, models_dir: str | Path, threads: int = 4):
    if kind in ("piper", "auto"):
        d = find_piper_voice(Path(models_dir))
        if d is not None:
            return PiperTTS(d, threads=threads)
        if kind == "piper":
            raise FileNotFoundError("piper voice missing - run scripts/download_models.py")
        log.warning("no TTS voice found: falling back to SynthTTS")
    return SynthTTS()
