"""Streaming speech recognition.

ASR runs *during* the utterance: every audio frame is pushed into the decoder as
it arrives, so at end-of-speech only the last ~100 ms remain to be decoded.

* :class:`MoonshineASR` (default) - Moonshine-tiny int8 run on the buffered utterance.
  It is invoked at the *provisional pause* (128 ms of silence), where its ~50-70 ms
  cost is hidden behind the speculative response; if the user does not resume, the
  final transcript is the cached pause transcript (0 ms at the real endpoint).
  Rate-limited partial transcripts (~1/s) feed the UI and semantic endpointing.
* :class:`SherpaASR` - k2/sherpa-onnx streaming Zipformer transducer (true streaming)
* :class:`OracleASR` - benchmark-only: returns the transcript hint the bench client
  sends with each utterance; isolates pipeline latency from ASR quality.  Never
  used unless selected explicitly or no ASR model is installed.
"""
from __future__ import annotations

import re

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_INCOMPLETE_TAIL = {
    "and", "or", "but", "so", "because", "the", "a", "an", "to", "of", "with", "um", "uh",
    "is", "are", "my", "your", "what", "which", "in", "on", "at", "for", "if", "then", "like",
}


def looks_incomplete(text: str) -> bool:
    """Cheap semantic-endpointing signal: utterance ends on a function word / filler."""
    words = text.lower().strip().rstrip(".?!,").split()
    return bool(words) and words[-1] in _INCOMPLETE_TAIL


def looks_complete(text: str) -> bool:
    """A partial transcript that already reads as a whole request (>= 3 words, no dangling tail)."""
    return len(text.split()) >= 3 and not looks_incomplete(text)


def normalize(text: str) -> str:
    """Compare transcripts ignoring case and punctuation ("What is it?" == "what is it")."""
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split())


class ASRStream:
    def accept(self, pcm: np.ndarray) -> None: ...
    def partial(self) -> str: ...
    def flush(self) -> str:
        """Best-effort transcript at a provisional pause (stream stays usable)."""
        return self.partial()
    def finalize(self) -> str: ...

    def invalidate(self) -> None:
        """Speech resumed after a pause: cached pause transcripts are stale."""


class SegmentStream(ASRStream):
    PARTIAL_EVERY_S = 1.0

    def __init__(self, engine: "MoonshineASR"):
        self.e = engine
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self.cache: str | None = None
        self._partial_at = 0
        self._partial = ""

    def accept(self, pcm: np.ndarray) -> None:
        self.chunks.append(np.array(pcm, dtype=np.float32, copy=True))
        self.n += len(pcm)

    def _run(self) -> str:
        chunks = list(self.chunks)       # snapshot: partials run on their own thread
        if not chunks:
            return ""
        x = np.concatenate(chunks)
        for attempt in range(2):          # a rare decoder error must not drop the user's turn
            try:
                return self.e.transcribe(x)
            except Exception:
                log.exception("moonshine decode failed (attempt %d, %.2f s of audio)", attempt + 1, len(x) / self.e.sr)
        return ""

    def partial(self) -> str:
        if self.cache is not None:      # a pause transcript is newer than any throttled partial
            return self.cache
        n = self.n
        if n - self._partial_at >= self.PARTIAL_EVERY_S * self.e.sr:
            self._partial_at = n
            self._partial = self._run()
        return self._partial

    def flush(self) -> str:
        self.cache = self._run()
        return self.cache

    def invalidate(self) -> None:
        self.cache = None

    def finalize(self) -> str:
        return self.cache if self.cache is not None else self._run()


class MoonshineASR:
    name = "moonshine-tiny"

    def __init__(self, model_dir: Path, sr: int = 16000, threads: int = 2):
        import sherpa_onnx

        d = model_dir
        self.name = "moonshine-base" if "base" in d.name else "moonshine-tiny"
        self.sr = sr
        self.rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(d / "preprocess.onnx"), encoder=str(d / "encode.int8.onnx"),
            uncached_decoder=str(d / "uncached_decode.int8.onnx"),
            cached_decoder=str(d / "cached_decode.int8.onnx"),
            tokens=str(d / "tokens.txt"), num_threads=threads)

    def transcribe(self, x: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(self.sr, x)
        self.rec.decode_stream(s)
        return s.result.text.strip()

    def new_stream(self) -> ASRStream:
        return SegmentStream(self)


class SherpaStream(ASRStream):
    def __init__(self, rec, sr: int):
        self.rec, self.sr = rec, sr
        self.s = rec.create_stream()

    def _decode(self) -> None:
        while self.rec.is_ready(self.s):
            self.rec.decode_stream(self.s)

    def _text(self) -> str:
        r = self.rec.get_result(self.s)
        return (r if isinstance(r, str) else getattr(r, "text", "")).strip().lower()

    def accept(self, pcm: np.ndarray) -> None:
        self.s.accept_waveform(self.sr, pcm)
        self._decode()

    def partial(self) -> str:
        return self._text()

    def flush(self) -> str:
        # Push right-context padding so the last word is emitted; the padding is
        # acoustically identical to the real silence that triggered the pause.
        self.s.accept_waveform(self.sr, np.zeros(int(0.32 * self.sr), dtype=np.float32))
        self._decode()
        return self._text()

    def finalize(self) -> str:
        self.s.accept_waveform(self.sr, np.zeros(int(0.32 * self.sr), dtype=np.float32))
        self.s.input_finished()
        self._decode()
        return self._text()


class SherpaASR:
    name = "sherpa-zipformer"

    def __init__(self, model_dir: Path, sr: int = 16000, threads: int = 2):
        import sherpa_onnx

        def pick(pattern: str) -> str:
            c = sorted(model_dir.glob(pattern))
            int8 = [p for p in c if "int8" in p.name]
            if not (int8 or c):
                raise FileNotFoundError(f"{pattern} not found in {model_dir}")
            return str((int8 or c)[0])

        self.sr = sr
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"),
            encoder=pick("encoder*.onnx"),
            decoder=str(sorted(model_dir.glob("decoder*.onnx"))[0]),
            joiner=pick("joiner*.onnx"),
            num_threads=threads,
            sample_rate=sr,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def new_stream(self) -> ASRStream:
        return SherpaStream(self.rec, self.sr)


class OracleStream(ASRStream):
    def __init__(self, engine: "OracleASR"):
        self.engine = engine

    def accept(self, pcm: np.ndarray) -> None:
        pass

    def partial(self) -> str:
        return self.engine.hint

    def finalize(self) -> str:
        return self.engine.hint


class OracleASR:
    name = "oracle"

    def __init__(self) -> None:
        self.hint = ""

    def new_stream(self) -> ASRStream:
        return OracleStream(self)


def find_sherpa_model(models_dir: Path) -> Path | None:
    for d in sorted(models_dir.glob("sherpa-onnx-streaming-zipformer*")):
        if (d / "tokens.txt").exists():
            return d
    return None


def load_asr(kind: str, models_dir: str | Path):
    models_dir = Path(models_dir)
    # base is markedly more accurate on real (accented, laptop-mic) speech for ~35 ms more,
    # which is hidden behind the endpoint wait; tiny is the fallback
    for name in ("sherpa-onnx-moonshine-base-en-int8", "sherpa-onnx-moonshine-tiny-en-int8"):
        moon = models_dir / name
        if kind in ("moonshine", "auto") and (moon / "tokens.txt").exists():
            return MoonshineASR(moon)
    if kind == "moonshine":
        raise FileNotFoundError(f"{moon} missing - run scripts/download_models.py")
    if kind in ("sherpa", "zipformer", "auto"):
        d = find_sherpa_model(models_dir)
        if d is not None:
            return SherpaASR(d)
        if kind in ("sherpa", "zipformer"):
            raise FileNotFoundError("streaming zipformer model missing - run scripts/download_models.py")
        log.warning("no ASR model found: falling back to OracleASR (benchmark transcript hints)")
    return OracleASR()
