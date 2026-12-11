"""Voice activity detection.

Two frame classifiers share one interface (``prob = vad(frame_f32[512])``):

* :class:`SileroVAD` - Silero VAD v5/v6 ONNX model (~0.1-0.3 ms / 32 ms frame on CPU).
* :class:`EnergyVAD` - dependency-free fallback using adaptive SNR and spectral
  flatness (rejects stationary noise such as fans / white noise).

:class:`VADStateMachine` turns frame probabilities into conversational events with
hysteresis, a minimum-speech guard, and *two* silence thresholds:

* ``provisional`` (default 128 ms) -> ``pause``  : start a speculative response
* ``endpoint``    (default 256 ms) -> ``end``    : commit the end of the utterance

and ``resume`` if speech restarts between the two (the speculative response is
discarded without the user ever hearing it).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_SAMPLES = 512          # 32 ms @ 16 kHz - Silero's native window
SAMPLE_RATE = 16000
FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE


class SileroVAD:
    name = "silero"

    def __init__(self, model_path: str | Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        names = {i.name for i in self.sess.get_inputs()}
        if not {"input", "state", "sr"} <= names:
            raise RuntimeError(f"unsupported Silero VAD model inputs: {names} (need v5+)")
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self.sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -64:]
        return float(out.reshape(-1)[0])


class EnergyVAD:
    """Adaptive-noise-floor SNR detector gated by spectral flatness and speech-band ratio."""

    name = "energy"

    def __init__(self) -> None:
        self._win = np.hanning(FRAME_SAMPLES).astype(np.float32)
        freqs = np.fft.rfftfreq(FRAME_SAMPLES, 1 / SAMPLE_RATE)
        self._band = (freqs >= 80) & (freqs <= 4000)       # male F0 can be ~85 Hz
        self.reset()

    def reset(self) -> None:
        self.noise_db: float | None = None

    def __call__(self, frame: np.ndarray) -> float:
        x = frame.astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-7)
        db = 20.0 * np.log10(rms)
        spec = np.abs(np.fft.rfft(x * self._win)) ** 2 + 1e-12
        band = spec[self._band]
        flatness = float(np.exp(np.mean(np.log(band))) / np.mean(band))
        band_ratio = float(band.sum() / spec.sum())
        if self.noise_db is None:
            self.noise_db = min(db, -50.0)
        snr = db - self.noise_db
        p_snr = 1.0 / (1.0 + np.exp(-(snr - 10.0) / 2.0))
        p_tonal = 1.0 / (1.0 + np.exp(-(0.42 - flatness) / 0.06))
        p = float(p_snr * p_tonal * (1.0 if band_ratio > 0.5 else 0.3))
        # noise-floor tracking: fast down, slow up (slower still while speech is likely)
        if db < self.noise_db:
            self.noise_db = 0.7 * self.noise_db + 0.3 * db
        else:
            rate = 0.002 if p > 0.5 else 0.03
            self.noise_db += rate * (db - self.noise_db)
        return p


def load_vad(backend: str, models_dir: str | Path):
    path = Path(models_dir) / "silero_vad.onnx"
    if backend in ("silero", "auto") and path.exists():
        return SileroVAD(path)
    if backend == "silero":
        raise FileNotFoundError(f"{path} missing - run scripts/download_models.py")
    return EnergyVAD()


@dataclass
class VADParams:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: float = 96
    provisional_silence_ms: float = 96
    endpoint_silence_ms: float = 256


class VADStateMachine:
    """Frame probabilities -> (kind, sample) events. Pure logic, unit-tested."""

    SILENCE, SPEECH = 0, 1

    def __init__(self, params: VADParams, frame_samples: int = FRAME_SAMPLES,
                 sample_rate: int = SAMPLE_RATE):
        self.p = params
        self.frame_samples = frame_samples
        self.frame_ms = frame_samples * 1000.0 / sample_rate
        self.reset()

    def reset(self) -> None:
        self.state = self.SILENCE
        self._run_ms = 0.0
        self._run_start = 0
        self._silence_ms = 0.0
        self._silence_start = 0
        self._paused = False
        self.last_prob = 0.0

    @property
    def in_speech(self) -> bool:
        return self.state == self.SPEECH

    def process(self, prob: float, frame_start_sample: int) -> list[tuple[str, int]]:
        self.last_prob = prob
        ev: list[tuple[str, int]] = []
        p = self.p
        if self.state == self.SILENCE:
            if prob >= p.threshold:
                if self._run_ms == 0.0:
                    self._run_start = frame_start_sample
                self._run_ms += self.frame_ms
                if self._run_ms >= p.min_speech_ms - 1e-6:
                    self.state = self.SPEECH
                    self._silence_ms = 0.0
                    self._paused = False
                    ev.append(("start", self._run_start))
            elif prob < p.neg_threshold or self._run_ms == 0.0:
                self._run_ms = 0.0
            # probabilities between neg and pos threshold keep the run but don't extend it
        else:
            if prob < p.neg_threshold:
                if self._silence_ms == 0.0:
                    self._silence_start = frame_start_sample
                self._silence_ms += self.frame_ms
                if not self._paused and self._silence_ms >= p.provisional_silence_ms - 1e-6:
                    self._paused = True
                    ev.append(("pause", self._silence_start))
                if self._silence_ms >= p.endpoint_silence_ms - 1e-6:
                    self.state = self.SILENCE
                    self._run_ms = 0.0
                    ev.append(("end", self._silence_start))
                    self._paused = False
                    self._silence_ms = 0.0
            elif prob >= p.threshold:
                if self._paused:
                    ev.append(("resume", frame_start_sample))
                self._paused = False
                self._silence_ms = 0.0
            # hysteresis band: hold current silence counter
        return ev
