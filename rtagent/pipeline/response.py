"""One assistant response: VLM token stream -> chunker -> TTS -> egress, fully pipelined.

    produce():  async for token in vlm.stream(...)  -> chunker -> text_q
    consume():  text_q -> TTS (thread) -> [gate] -> egress.send_audio

The two coroutines overlap: chunk N+1 is generated/synthesised while chunk N is
being played.  ``gate`` lets a *speculative* response (started at the provisional
pause) do all of its work but hold its audio until the endpoint is committed.
Cancellation = ``task.cancel()``: the VLM HTTP stream is closed by the async
context manager, queued audio is purged by :meth:`Egress.drop`.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from ..llm.providers import SYSTEM_PROMPT, TEXT_SYSTEM_PROMPT
from .chunker import SpeechChunker
from ..llm.intent import needs_vision, refers_to_past
from ..vision.keyframes import Selection

if TYPE_CHECKING:  # pragma: no cover
    from ..session import Session


log = logging.getLogger(__name__)


def _now() -> float:
    return time.time() * 1000.0


class Response:
    def __init__(self, session: "Session", gen: int, transcript: str, utt_start_ms: float,
                 utt_end_ms: float, speculative: bool):
        self.s = session
        self.gen = gen
        self.transcript = transcript
        self.utt_start_ms, self.utt_end_ms = utt_start_ms, utt_end_ms
        self.speculative = speculative
        self.gate = asyncio.Event()
        self.marks: dict[str, float] = {"created": _now()}
        self.full_text = ""
        self.chunks: list[tuple[str, float, float]] = []   # (text, audio_offset_ms, dur_ms)
        self.tts_ms: list[float] = []
        self.selection = None
        self.route = "vision"       # "text": fast text model over background descriptions
        self.early = False          # started from a partial transcript, before the user finished
        self.done = False
        self.cancelled = False
        self.committed = False
        self.error: str | None = None
        self.end_ev = None          # SpeechEnd that committed this response
        self.turn = 0
        self.task = asyncio.create_task(self._run(), name=f"response-{gen}")

    def mark(self, k: str, v: float | None = None) -> None:
        self.marks.setdefault(k, v if v is not None else _now())

    def commit(self) -> None:
        self.committed = True
        self.mark("gate_open")
        self.gate.set()

    def cancel(self) -> None:
        self.cancelled = True
        self.task.cancel()

    def spoken_text(self, played_ms: float) -> str:
        """Text the user actually heard (chunk granularity, partial last chunk by ratio)."""
        out = []
        for text, off, dur in self.chunks:
            if off >= played_ms:
                break
            if off + dur <= played_ms:
                out.append(text)
            else:
                words = text.split()
                k = max(1, int(len(words) * (played_ms - off) / max(dur, 1)))
                out.append(" ".join(words[:k]))
        return " ".join(out)

    async def _run(self) -> None:
        s = self.s
        st = s.settings
        loop = asyncio.get_running_loop()
        try:
            if st.vision_skip_nonvisual and not needs_vision(self.transcript):
                self.selection = sel = Selection()     # e.g. "what did I ask you?": no frames needed
            else:
                self.selection = sel = s.vision.buffer.select(
                    self.utt_start_ms, self.utt_end_ms, st.vision_max_frames_per_turn, st.vision_token_budget)
            self.mark("frames_selected")
            llm, system = s.engines.vlm, SYSTEM_PROMPT
            if s.engines.answer_llm is not None and (
                    not sel.frames
                    or (s.describer is not None and await s.describer.ensure(sel.frames, st.caption_wait_ms))):
                # every frame this turn needs is already described: the VLM is off the critical path
                self.route = "text"
                llm = s.engines.answer_llm
                system = getattr(llm, "text_system", TEXT_SYSTEM_PROMPT)
                text_sel = sel
                if len(sel.frames) > 1 and not refers_to_past(self.transcript):
                    # a small text model mixes up views: give it only the current one unless asked
                    text_sel = Selection(frames=sel.frames[-1:], tokens=sel.frames[-1].tokens)
                messages = s.memory.build_text(self.transcript, text_sel, self.utt_end_ms,
                                               max_turns=st.answer_history_turns)
            else:
                messages = s.memory.build(self.transcript, sel, self.utt_end_ms)
            self.mark("route_decided")
            if st.log_prompts:
                log.info("gen %d frames: %s", self.gen, "; ".join(
                    f"#{k.id} {k.reason} {(self.utt_end_ms - k.capture_ms) / 1000:+.1f}s ago "
                    f"caption={k.caption[:40]!r}" for k in sel.frames))
                last = " | ".join(b.get("text", "[image]") for b in messages[-1]["content"])
                log.info("gen %d route=%s history=%d msgs prompt: %s", self.gen, self.route,
                         len(messages) - 1, last[:600])
            text_q: asyncio.Queue[str | None] = asyncio.Queue()

            async def produce():
                chunker = SpeechChunker(st.tts_first_min_words, st.tts_first_max_words,
                                        st.tts_min_words, st.tts_max_words)
                self.mark("llm_request")
                async for tok in llm.stream(system, messages):
                    self.mark("llm_first_token")
                    self.full_text += tok
                    for c in chunker.push(tok):
                        self.mark("first_chunk_text")
                        text_q.put_nowait(c)
                self.mark("llm_done")
                if st.log_prompts:
                    log.info("gen %d answer (first token %.0f ms): %s", self.gen,
                             self.marks.get("llm_first_token", 0) - self.marks.get("llm_request", 0),
                             self.full_text[:200])
                for c in chunker.flush():
                    self.mark("first_chunk_text")
                    text_q.put_nowait(c)
                text_q.put_nowait(None)

            async def consume():
                offset = 0.0
                tts = s.engines.tts
                while (chunk := await text_q.get()) is not None:
                    t0 = time.perf_counter()
                    pcm = await loop.run_in_executor(s.engines.tts_exec, tts.synth, chunk)
                    self.tts_ms.append((time.perf_counter() - t0) * 1000)
                    self.mark("first_tts_done")
                    await self.gate.wait()
                    if not self.chunks:
                        s.egress.on_first_audio(self.gen, self._on_first_audio)
                    s.audio.note_reference(pcm)          # residual-echo gate reference level
                    dur = s.egress.send_audio(self.gen, tts.sample_rate, pcm)
                    self.chunks.append((chunk, offset, dur))
                    s.egress.send_json({"type": "assistant_text", "gen": self.gen, "text": chunk,
                                        "offset_ms": round(offset)})
                    offset += dur

            try:
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(produce())
                    tg.create_task(consume())
                self.mark("synth_done")
            except* Exception as eg:   # provider/network errors end the turn gracefully
                self._fail("; ".join(repr(e) for e in eg.exceptions))
        except Exception as e:   # selection / prompt building
            self._fail(repr(e))
        finally:
            self.done = True

    def _fail(self, msg: str) -> None:
        self.error = msg[:300]
        self.s.egress.send_json({"type": "error", "gen": self.gen, "message": self.error})

    def _on_first_audio(self, wall_ms: float) -> None:
        self.mark("first_audio_sent", wall_ms)
        self.s.on_first_audio(self)
