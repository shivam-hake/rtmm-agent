"""Audio perception worker: framing -> VAD -> endpointing -> streaming ASR.

Runs inside the event loop because Silero costs ~0.2 ms per 32 ms frame; the ASR
decoder runs on a dedicated single-thread executor (FIFO order is preserved, and
it can never starve VAD).  All events for an utterance are emitted through one
ordered publisher so that, e.g., ``pause`` is always observed before ``resume``.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from pathlib import Path
from bisect import bisect_right
from collections import deque
from concurrent.futures import Executor
from typing import Any, Callable

import numpy as np

from ..asr import ASRStream, looks_incomplete
from ..events import (EventBus, SpeechEnd, SpeechPause, SpeechResume, SpeechStart,
                      Transcript)
from .vad import FRAME_SAMPLES, VADParams, VADStateMachine


log = logging.getLogger(__name__)


class AudioPerception:
    PARTIAL_EVERY_FRAMES = 5   # ~160 ms
    ECHO_TAIL_S = 0.3          # room reverberation after playback ends

    def __init__(self, settings, vad, asr_engine, bus: EventBus, asr_executor: Executor):
        self.s = settings
        self.vad = vad
        self.asr = asr_engine
        self.bus = bus
        self.exec = asr_executor
        # live partials get their own worker so the end-of-speech transcription never queues
        # behind one (it was the main source of late speculative starts)
        from concurrent.futures import ThreadPoolExecutor
        self._partial_exec = ThreadPoolExecutor(1, thread_name_prefix="asr-partial")
        self.sr = settings.sample_rate
        self.params = VADParams(
            threshold=settings.vad_threshold,
            neg_threshold=settings.vad_neg_threshold,
            min_speech_ms=settings.vad_min_speech_ms,
            provisional_silence_ms=settings.vad_provisional_silence_ms,
            endpoint_silence_ms=settings.vad_endpoint_silence_ms,
        )
        self.sm = VADStateMachine(self.params, FRAME_SAMPLES, self.sr)
        self._buf = np.zeros(0, dtype=np.float32)
        self.samples = 0            # samples consumed by the VAD
        self.received = 0           # samples received from the client
        self._cap_idx: deque[int] = deque(maxlen=4096)
        self._cap_ms: deque[float] = deque(maxlen=4096)
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, settings.vad_preroll_ms // 32))
        self.stream: ASRStream | None = None
        self._utt_start_capture = 0.0
        self._frames_in_utt = 0
        self._last_partial = ""
        self._ordered: asyncio.Queue = asyncio.Queue()
        self._utt_audio: list | None = None
        self._publisher = asyncio.create_task(self._publish_loop(), name="vad-publisher")
        self.vad_us: deque[float] = deque(maxlen=2000)   # per-frame VAD cost (profiling)
        self.bargein_mode = False
        self.ref_rms = 0.0                                # loudness of the agent's own voice
        self.ref_until = 0.0                              # monotonic time its playback ends
        m = getattr(settings, "bargein_echo_margin_db", 0.0)
        self.echo_gain = 10 ** (m / 20) if m else 0.0
        self.echo_checks = 0
        self.echo_gated = 0

    # ------------------------------------------------------------------ helpers
    def capture_ms_at(self, sample: int) -> float:
        """Client capture wall-clock (ms) of an audio-timeline sample index."""
        if not self._cap_idx:
            return time.time() * 1000.0
        idx = list(self._cap_idx)
        i = max(0, bisect_right(idx, sample) - 1)
        return self._cap_ms[i] + (sample - idx[i]) * 1000.0 / self.sr

    def set_bargein_mode(self, on: bool) -> None:
        self.bargein_mode = on
        self.params.min_speech_ms = self.s.bargein_min_speech_ms if on else self.s.vad_min_speech_ms

    def note_reference(self, pcm16: np.ndarray) -> None:
        """Agent audio about to be played: learn its loudness for the residual-echo gate."""
        x = pcm16.astype(np.float32) / 32768.0
        n = len(x) // FRAME_SAMPLES
        if n == 0:
            return
        rms = np.sqrt((x[:n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES) ** 2).mean(1))
        voiced = rms[rms > 1e-3]
        if voiced.size:
            self.ref_rms = max(self.ref_rms * 0.5, float(np.percentile(voiced, 90)))
        # echo can only exist while this audio plays: extend the playback window by its duration
        now = time.monotonic()
        self.ref_until = max(now, self.ref_until) + len(pcm16) / self.sr

    def _echo_gated(self, frame: np.ndarray) -> bool:
        """True if, while the agent talks, this frame is too quiet to be anything but its echo."""
        if not (self.bargein_mode and self.echo_gain and self.ref_rms > 0) or self.sm.in_speech:
            return False
        if time.monotonic() > self.ref_until + self.ECHO_TAIL_S:   # playback over: no echo left
            return False
        self.echo_checks += 1
        if float(np.sqrt((frame ** 2).mean())) < self.ref_rms * self.echo_gain:
            self.echo_gated += 1
            return True
        return False

    def _submit(self, fn: Callable, *args) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(self.exec, fn, *args)

    def _emit(self, ev: Any) -> None:
        self._ordered.put_nowait(ev)

    def _emit_after(self, fut: asyncio.Future, build: Callable[[Any], Any]) -> None:
        self._ordered.put_nowait((fut, build))

    async def _publish_loop(self) -> None:
        while True:
            item = await self._ordered.get()
            if isinstance(item, tuple):
                fut, build = item
                try:
                    res = await fut
                except Exception:  # ASR failure must not kill the session
                    log.exception("ASR call failed")
                    res = ""
                ev = build(res)
                if ev is not None:
                    self.bus.publish(ev)
            else:
                self.bus.publish(item)

    def close(self) -> None:
        self._publisher.cancel()
        self._partial_exec.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ ingest
    def push(self, pcm16: bytes | memoryview, capture_ms: float) -> None:
        x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self._cap_idx.append(self.received)
        self._cap_ms.append(capture_ms)
        self.received += len(x)
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x
        while self._buf.size >= FRAME_SAMPLES:
            frame, self._buf = self._buf[:FRAME_SAMPLES], self._buf[FRAME_SAMPLES:]
            self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> None:
        start = self.samples
        self.samples += FRAME_SAMPLES
        t0 = time.perf_counter()
        prob = self.vad(frame)            # always run: keeps the VAD's recurrent state continuous
        self.vad_us.append((time.perf_counter() - t0) * 1e6)
        if self._echo_gated(frame):
            prob = 0.0
        was_speech = self.sm.in_speech
        events = self.sm.process(prob, start)
        fed = False
        for kind, sample in events:
            if kind == "start":
                self.stream = self.asr.new_stream()
                self.params.endpoint_silence_ms = self.s.vad_endpoint_silence_ms
                self._frames_in_utt = 0
                self._last_partial = ""
                self._utt_start_capture = self.capture_ms_at(sample)
                pre = np.concatenate(list(self._preroll) + [frame])
                self._submit(self.stream.accept, pre)
                self._utt_audio = [pre] if self.s.dump_utterances else None
                fed = True
                self._emit(SpeechStart(sample=sample, capture_ms=self._utt_start_capture))
            elif kind == "pause" and self.stream is not None:
                cap = self.capture_ms_at(sample)
                fut = self._submit(self.stream.flush)
                self._emit_after(fut, lambda txt, s=sample, c=cap: self._on_pause(txt, s, c))
            elif kind == "resume":
                if self.stream is not None:
                    self._submit(self.stream.invalidate)
                self._emit(SpeechResume(sample=sample))
            elif kind == "end" and self.stream is not None:
                detect = time.time() * 1000.0
                t_det = time.perf_counter()
                cap = self.capture_ms_at(sample)
                fut = self._submit(self.stream.finalize)
                start_cap = self._utt_start_capture
                audio = np.concatenate(self._utt_audio) if self._utt_audio else None
                self._utt_audio = None
                self._emit_after(fut, lambda txt, s=sample, c=cap, d=detect, t=t_det, sc=start_cap, a=audio:
                                 self._on_end(txt, a, SpeechEnd(
                                     sample=s, capture_ms=c, start_capture_ms=sc, transcript=txt, detect_ms=d,
                                     asr_ms=(time.perf_counter() - t) * 1000.0)))
                self.stream = None
                self.params.endpoint_silence_ms = self.s.vad_endpoint_silence_ms
        if self.sm.in_speech and was_speech and not fed and self.stream is not None:
            self._submit(self.stream.accept, frame)
            if self._utt_audio is not None:
                self._utt_audio.append(frame)
            self._frames_in_utt += 1
            if self._frames_in_utt % self.PARTIAL_EVERY_FRAMES == 0:
                stream = self.stream
                fut = asyncio.get_running_loop().run_in_executor(self._partial_exec, stream.partial)
                # published on completion, outside the ordered queue: a slow partial must never
                # delay the pause/end events behind it; results for a finished utterance are dropped
                fut.add_done_callback(lambda f, st=stream: self._partial_done(f, st))
        self._preroll.append(frame)

    def _on_end(self, text: str, audio, ev: SpeechEnd) -> SpeechEnd:
        fixed = self._fallback(ev.transcript, "final")
        if fixed != ev.transcript:
            ev = dataclasses.replace(ev, transcript=fixed)
        if audio is not None:      # RTA_DUMP_UTTERANCES=1: keep what the server heard, for debugging
            import re
            import wave
            d = Path(self.s.runs_dir) / "utterances"
            d.mkdir(parents=True, exist_ok=True)
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
            name = time.strftime("%H%M%S") + "_" + (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "empty")
            with wave.open(str(d / f"{name}.wav"), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(self.sr)
                w.writeframes(pcm.tobytes())
            rms = float(np.sqrt((audio ** 2).mean()))
            log.info("utterance %s.wav  %.2fs  rms %.1f dBFS  peak %.1f dBFS  heard=%r", name, len(audio) / self.sr,
                     20 * np.log10(rms + 1e-9), 20 * np.log10(np.abs(audio).max() + 1e-9), text)
        return ev

    def _fallback(self, text: str, where: str) -> str:
        """Never lose a turn to an empty final transcript when a partial already heard words."""
        if not text.strip() and len(self._last_partial.split()) >= 2:   # words, not noise like "12."
            log.warning("empty %s transcript, using the last partial %r", where, self._last_partial)
            return self._last_partial
        return text

    def _on_pause(self, text: str, sample: int, cap: float) -> SpeechPause:
        text = self._fallback(text, "pause")
        # the pause transcript covers the whole utterance, so it supersedes the last periodic
        # partial (which can lag by up to ~160 ms and miss a short final word)
        if self.sm.in_speech:
            self.params.endpoint_silence_ms = (self.s.vad_endpoint_extended_ms if looks_incomplete(text)
                                               else self.s.vad_endpoint_silence_ms)
        return SpeechPause(sample=sample, capture_ms=cap, transcript=text)

    def _partial_done(self, fut, stream) -> None:
        if fut.cancelled() or fut.exception() is not None or self.stream is not stream:
            return
        ev = self._on_partial(fut.result())
        if ev is not None:
            self.bus.publish(ev)

    def _on_partial(self, text: str):
        # semantic endpointing: wait longer if the user is mid-phrase ("and the ...")
        incomplete = looks_incomplete(text)
        self.params.endpoint_silence_ms = (self.s.vad_endpoint_extended_ms if incomplete
                                           else self.s.vad_endpoint_silence_ms)
        if text and text != self._last_partial:
            self._last_partial = text
            return Transcript(text=text, final=False)
        return None
