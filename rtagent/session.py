"""Session orchestrator (dialogue manager).

Layering (each box communicates only through queues/events):

    transport(ingress) --audio--> AudioPerception --SpeechStart/Pause/Resume/End--+
                       --video--> VisionWorker ----> VisualBuffer                 |
                                                                                  v
    transport(egress) <--audio/ctrl-- Response(VLM->chunker->TTS) <-- Session turn loop

Turn-taking state machine::

    LISTENING --pause--> SPECULATING --resume--> LISTENING      (speculation discarded, never heard)
                                     --end(same text)--> RESPONDING (gate opens, audio flows)
              --end(no speculation / text changed)--> RESPONDING
    RESPONDING|SPEAKING --SpeechStart--> barge-in: cancel task, purge egress, send cancel
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .asr import OracleASR, load_asr, looks_complete, looks_incomplete, normalize
from .audio.perception import AudioPerception
from .audio.vad import EnergyVAD, SileroVAD, load_vad
from .config import Settings
from .vision.describer import SceneDescriber
from .events import (KeyframeAdded, SpeechEnd, SpeechPause, SpeechResume, SpeechStart,
                     Transcript, EventBus)
from .llm.providers import TEXT_SYSTEM_PROMPT, load_answer_llm, load_vlm
from .memory import ConversationMemory
from .metrics import Telemetry
from .pipeline.response import Response
from .transport.egress import Egress
from .tts import load_tts
from .vision.worker import VisionWorker

log = logging.getLogger(__name__)


def _now() -> float:
    return time.time() * 1000.0


@dataclass
class Engines:
    """Process-wide, shareable model handles and executors."""

    settings: Settings
    vad_proto: Any
    asr: Any
    tts: Any
    vlm: Any
    answer_llm: Any                 # fast text model for caption-ahead answering, or None
    tts_exec: ThreadPoolExecutor
    vision_exec: ThreadPoolExecutor
    telemetry: Telemetry

    @classmethod
    def load(cls, s: Settings) -> "Engines":
        return cls(
            settings=s,
            vad_proto=load_vad(s.vad_backend, s.models_dir),
            asr=load_asr(s.asr, s.models_dir),
            tts=load_tts(s.tts, s.models_dir, s.tts_threads),
            vlm=load_vlm(s),
            answer_llm=load_answer_llm(s),
            tts_exec=ThreadPoolExecutor(1, thread_name_prefix="tts"),
            vision_exec=ThreadPoolExecutor(2, thread_name_prefix="vision"),
            telemetry=Telemetry(s.runs_dir),
        )

    def new_vad(self):
        if isinstance(self.vad_proto, SileroVAD):
            v = SileroVAD.__new__(SileroVAD)       # share the ORT session, own the RNN state
            v.sess, v._sr = self.vad_proto.sess, self.vad_proto._sr
            v.reset()
            return v
        return EnergyVAD()

    def new_asr(self):
        return OracleASR() if isinstance(self.asr, OracleASR) else self.asr

    def describe(self) -> dict:
        return {"vad": getattr(self.vad_proto, "name", "?"), "asr": getattr(self.asr, "name", "?"),
                "tts": getattr(self.tts, "name", "?"), "vlm": getattr(self.vlm, "name", "?"),
                "answer": getattr(self.answer_llm, "name", None),
                "tts_sample_rate": self.tts.sample_rate}


class Session:
    def __init__(self, settings: Settings, engines: Engines, egress: Egress, session_id: str,
                 memory: ConversationMemory):
        self.settings = settings
        self.engines = engines
        self.egress = egress
        self.id = session_id
        self.memory = memory
        self.tel = engines.telemetry
        self.bus = EventBus()
        self.asr = engines.new_asr()
        self._asr_exec = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.audio = AudioPerception(settings, engines.new_vad(), self.asr, self.bus, self._asr_exec)
        self.vision = VisionWorker(settings, self.bus, engines.vision_exec)
        self.describer: SceneDescriber | None = None
        if engines.answer_llm is not None:          # caption-ahead answering
            self.describer = SceneDescriber(settings, engines.vlm)
            self.vision.on_keyframe = self.describer.on_keyframe
        self.gen = 0
        self.turn = 0
        self.active: Response | None = None
        self.speculative: Response | None = None
        self.utt_start_ms = 0.0
        self._early_left = settings.early_start_max
        self._bg: set[asyncio.Task] = set()      # fire-and-forget tasks (kept referenced)
        self._awake: asyncio.Task | None = None   # GPU keep-awake loop while the user speaks
        self.clock_offset_ms = 0.0      # server_clock - client_clock
        self._best_rtt = float("inf")
        self.rtt_ms: float | None = None
        self.in_seq = {"audio": -1, "video": -1}
        self.stats = {"audio_frames": 0, "audio_seq_gaps": 0, "video_frames": 0, "video_seq_gaps": 0, "spec_started": 0,
                      "spec_hits": 0, "spec_discarded": 0, "early_started": 0, "early_hits": 0, "bargeins": 0, "turns": 0}
        self._tasks = [
            asyncio.create_task(self._turn_loop(), name="turn-loop"),
            asyncio.create_task(self._ui_loop(), name="ui-loop"),
            asyncio.create_task(self._housekeeping(), name="housekeeping"),
        ]

    # ------------------------------------------------------------------ ingress
    def on_audio(self, seq: int, ts_ms: float, pcm) -> None:
        self._check_seq("audio", seq)
        self.stats["audio_frames"] += 1
        self.audio.push(pcm, ts_ms)

    def on_video(self, seq: int, ts_ms: float, jpeg) -> None:
        self._check_seq("video", seq)
        self.stats["video_frames"] += 1
        self.vision.push(bytes(jpeg), ts_ms + self.clock_offset_ms)

    def _check_seq(self, kind: str, seq: int) -> None:
        last = self.in_seq[kind]
        if last >= 0 and seq != last + 1:
            self.stats[f"{kind}_seq_gaps"] += 1     # lost / reordered frames (UDP-style accounting)
        self.in_seq[kind] = seq

    def on_json(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "pong":
            rtt = _now() - float(msg["t"])
            if rtt < self._best_rtt + 2:      # keep the offset from the lowest-RTT exchanges
                self._best_rtt = min(self._best_rtt, rtt)
                self.clock_offset_ms = (float(msg["t"]) + rtt / 2) - float(msg["client_ms"])
            self.rtt_ms = rtt
        elif t == "asr_hint" and isinstance(self.asr, OracleASR):
            self.asr.hint = str(msg.get("text", ""))
        elif t == "playback":
            self.egress.client_progress(int(msg["gen"]), float(msg.get("played_ms", 0)),
                                        bool(msg.get("ended")))
        elif t == "text":
            # typed input: same pipeline, no audio endpointing
            now_client = _now() - self.clock_offset_ms
            self.bus.publish(SpeechEnd(sample=self.audio.samples, capture_ms=now_client,
                                       start_capture_ms=now_client, transcript=str(msg.get("text", "")),
                                       detect_ms=_now(), asr_ms=0.0))
        elif t == "reset":
            self.memory.clear()
        elif t == "stop":           # UI stop button
            if self.is_speaking():
                self._interrupt(None, reason="client_stop")
        elif t == "client_bargein":
            self.tel.record("client_bargein", {"session": self.id, **{k: msg.get(k) for k in ("gen", "duck_ms")}})

    # ------------------------------------------------------------------ turn loop
    def _srv(self, client_ms: float) -> float:
        return client_ms + self.clock_offset_ms

    def is_speaking(self) -> bool:
        r = self.active
        if r is None or r.cancelled:
            return False
        if not r.done:
            return True      # committed and still generating (thinking or talking)
        return self.egress.pending_audio(r.gen) or self.egress.playback_active(r.gen)

    async def _turn_loop(self) -> None:
        q = self.bus.subscribe(SpeechStart, SpeechPause, SpeechResume, SpeechEnd, Transcript)
        while True:
            ev = await q.get()
            if self.settings.log_prompts and not isinstance(ev, Transcript):
                log.info("turn-loop %s %s", type(ev).__name__, getattr(ev, "transcript", ""))
            try:
                if isinstance(ev, Transcript):
                    self._maybe_early_start(ev)
                elif isinstance(ev, SpeechStart):
                    self._early_left = self.settings.early_start_max
                    self._prewarm_answerer()
                    self._keep_awake(True)
                    self.utt_start_ms = self._srv(ev.capture_ms)
                    if self.is_speaking():
                        self._interrupt(ev)
                    self.egress.send_json({"type": "vad", "state": "speech", "sample": ev.sample})
                elif isinstance(ev, SpeechPause):
                    self.egress.send_json({"type": "vad", "state": "pause"})
                    text = ev.transcript.strip()
                    # start early only on something that reads as a whole request (>= 3 words, no
                    # dangling tail): a 2-word fragment like "What shape?" is usually mid-sentence,
                    # and a discarded start would hold the (serial) local model for the real one
                    if self.settings.speculative and looks_complete(text):
                        if self.speculative is not None and normalize(self.speculative.transcript) != normalize(text):
                            self._discard_speculation()      # early start guessed a different request
                        if self.speculative is None:
                            self._keep_awake(False)          # the answer request goes next
                            self.speculative = self._start(text, self._srv(ev.capture_ms), True)
                            self.stats["spec_started"] += 1
                elif isinstance(ev, SpeechResume):
                    self.egress.send_json({"type": "vad", "state": "resume"})
                    self._keep_awake(True)
                    self._discard_speculation()
                elif isinstance(ev, SpeechEnd):
                    self._keep_awake(False)
                    self._on_end(ev)
            except Exception:   # never let one bad event kill the session
                log.exception("turn loop error")

    def _prewarm_answerer(self) -> None:
        """User started talking: let a local answer model wake up and pre-read the prompt prefix."""
        llm = self.engines.answer_llm
        if self.settings.answer_prewarm and llm is not None and hasattr(llm, "prewarm"):
            # pre-read history + the latest description as "current view": usually the description
            # the question will be answered from, so at question time only the question is new
            last = self.describer.last if self.describer is not None else None
            prefix = self.memory.text_prefix(last.caption if last is not None else "")
            t = asyncio.create_task(llm.prewarm(getattr(llm, "text_system", TEXT_SYSTEM_PROMPT),
                                                self.memory.history(self.settings.answer_history_turns,
                                                                    notes=False), prefix))
            self._bg.add(t)
            t.add_done_callback(self._bg.discard)

    def _keep_awake(self, on: bool) -> None:
        """While the user talks, ping a local answer model every 250 ms so the GPU is at full
        clock when the question ends (measured: first token p50 146 -> 94 ms, no ~900 ms outliers).
        Stopped as soon as an answer starts, so the real request never queues behind a ping."""
        if self._awake is not None:
            self._awake.cancel()
            self._awake = None
        llm = self.engines.answer_llm
        if on and self.settings.answer_keep_awake and llm is not None and hasattr(llm, "ping"):
            async def loop():
                for _ in range(60):                  # at most ~15 s of speech
                    await asyncio.sleep(0.25)
                    await llm.ping()
            self._awake = asyncio.create_task(loop())

    def _maybe_early_start(self, ev: Transcript) -> None:
        """Partial transcript during speech: start answering if it already reads as complete."""
        if (ev.final or not self.settings.speculative or self._early_left <= 0
                or not self.audio.sm.in_speech or not looks_complete(ev.text)):
            return
        if self.speculative is not None and normalize(self.speculative.transcript) == normalize(ev.text):
            return
        self._discard_speculation()
        now_srv = self._srv(self.audio.capture_ms_at(self.audio.samples))
        self.speculative = self._start(ev.text.strip(), now_srv, True)
        self.speculative.early = True
        self._early_left -= 1
        self.stats["early_started"] += 1

    def _start(self, text: str, utt_end_srv: float, speculative: bool) -> Response:
        self.gen += 1
        return Response(self, self.gen, text, self.utt_start_ms, utt_end_srv, speculative)

    def _discard_speculation(self) -> None:
        if self.speculative is not None:
            self.speculative.cancel()
            self.egress.drop(self.speculative.gen)
            self.speculative = None
            self.stats["spec_discarded"] += 1

    def _on_end(self, ev: SpeechEnd) -> None:
        text = ev.transcript.strip()
        self.egress.send_json({"type": "vad", "state": "end"})
        self.egress.send_json({"type": "transcript", "text": text, "final": True})
        if not text:
            self._discard_speculation()
            return
        if self.active is not None and not self.active.cancelled and self.is_speaking():
            self._interrupt(None, reason="new_turn")
        spec = self.speculative
        self.speculative = None
        if spec is not None and normalize(spec.transcript) == normalize(text) and not spec.cancelled:
            r = spec
            self.stats["spec_hits"] += 1
            if spec.early:
                self.stats["early_hits"] += 1
        else:
            if spec is not None:
                spec.cancel()
                self.egress.drop(spec.gen)
                self.stats["spec_discarded"] += 1
            if self.utt_start_ms == 0 or ev.start_capture_ms == ev.capture_ms:
                self.utt_start_ms = self._srv(ev.start_capture_ms)
            r = self._start(text, self._srv(ev.capture_ms), False)
        r.end_ev = ev
        r.turn = self.turn = self.turn + 1
        self.stats["turns"] += 1
        r.commit()
        self.active = r
        self.egress.send_json({"type": "response_start", "gen": r.gen, "turn": r.turn,
                               "speculative": r.speculative,
                               "speech_end_ms": ev.capture_ms})   # client clock: lets the client measure TTFAB
        r.task.add_done_callback(lambda _t, r=r: self._on_done(r))

    def on_first_audio(self, r: Response) -> None:
        if r is not self.active:
            return
        self.audio.set_bargein_mode(True)
        rep = self._report(r)
        self.tel.record("turn", rep)
        self.egress.send_json({"type": "metrics", "turn": rep})

    def _on_done(self, r: Response) -> None:
        if r.cancelled or r is not self.active:
            return
        self.memory.add_user(r.transcript, len(r.selection.frames) if r.selection else 0)
        self.memory.add_assistant(r.full_text)
        self.egress.send_json({"type": "response_end", "gen": r.gen, "text": r.full_text,
                               "tts_ms": [round(x, 1) for x in r.tts_ms]})

    def _interrupt(self, ev: SpeechStart | None, reason: str = "barge_in") -> None:
        r = self.active
        if r is None:
            return
        t0 = time.perf_counter()
        detect_wall = ev.wall_ms if ev else _now()
        r.cancel()
        self.egress.drop(r.gen)
        played = self.egress.played_ms(r.gen)
        exec_ms = (time.perf_counter() - t0) * 1000
        self.stats["bargeins"] += 1
        heard = r.spoken_text(played)
        if not r.done or heard:
            self.memory.add_user(r.transcript, len(r.selection.frames) if r.selection else 0)
            if heard:
                self.memory.add_assistant(heard + " [interrupted]")
        rec = {"session": self.id, "gen": r.gen, "reason": reason, "played_ms": round(played),
               "heard": heard,
               "bargein_detect_ms": round(detect_wall - self._srv(ev.capture_ms), 1) if ev else None,
               "bargein_cancel_exec_ms": round(exec_ms, 3)}

        def sent(wall: float, rec=rec, d=detect_wall):
            rec["cancel_sent_after_detect_ms"] = round(wall - d, 2)
            self.tel.record("bargein", rec)

        self.egress.send_json({"type": "cancel", "gen": r.gen, "reason": reason,
                               "onset_ms": ev.capture_ms if ev else None, "detect_ms": detect_wall},
                              priority=True, on_sent=sent)
        self.active = None
        self.audio.set_bargein_mode(False)

    def _report(self, r: Response) -> dict:
        ev: SpeechEnd = r.end_ev
        m = r.marks
        end = self._srv(ev.capture_ms)
        sel = r.selection

        def d(a, b):
            return round(m[a] - m[b], 1) if a in m and b in m else None
        return {
            "session": self.id, "turn": r.turn, "gen": r.gen, "transcript": r.transcript,
            "speculative": r.speculative,
            "server_ttfab_ms": round(m["first_audio_sent"] - end, 1),
            "endpoint_wait_ms": round(ev.detect_ms - end, 1),
            "asr_finalize_ms": round(ev.asr_ms, 1),
            "pipeline_start_rel_end_ms": round(m["created"] - end, 1),
            "llm_ttft_ms": d("llm_first_token", "llm_request"),
            "first_chunk_ms": d("first_chunk_text", "llm_request"),
            "tts_first_ms": round(r.tts_ms[0], 1) if r.tts_ms else None,
            "gate_open_rel_end_ms": round(m["gate_open"] - end, 1),
            "frames": len(sel.frames) if sel else 0,
            "image_tokens": sel.tokens if sel else 0,
            "naive_image_tokens": sel.naive_tokens if sel else 0,
            "select_ms": round(sel.select_ms, 2) if sel else None,
            "route": r.route,
            "early_start": r.early,
            "route_wait_ms": d("route_decided", "frames_selected"),
            "clock_offset_ms": round(self.clock_offset_ms, 1),
        }

    # ------------------------------------------------------------------ telemetry to UI
    async def _ui_loop(self) -> None:
        q = self.bus.subscribe(KeyframeAdded, Transcript)
        while True:
            ev = await q.get()
            if isinstance(ev, KeyframeAdded):
                self.egress.send_json({"type": "keyframe", "id": ev.frame_id, "novelty": ev.novelty,
                                       "reason": ev.reason, "thumb": ev.thumb_b64})
            elif isinstance(ev, Transcript):
                self.egress.send_json({"type": "transcript", "text": ev.text, "final": ev.final})

    async def _housekeeping(self) -> None:
        hb = self.settings.heartbeat_s
        last_ping = 0.0
        while True:
            await asyncio.sleep(0.1)
            if self.active is not None and self.active.done and not self.is_speaking():
                self.audio.set_bargein_mode(False)
            if time.monotonic() - last_ping >= hb:
                last_ping = time.monotonic()
                self.egress.send_json({"type": "ping", "t": _now()})
                self.egress.send_json({"type": "stats", "session": self.stats,
                                       "vision": self.vision.stats,
                                       "describer": self.describer.stats if self.describer else None,
                                       "vision_ms_p50": _p50(self.vision.proc_ms),
                                       "vad_us_p50": _p50(self.audio.vad_us),
                                       "echo_gate": {"checked": self.audio.echo_checks,
                                                     "gated": self.audio.echo_gated},
                                       "rtt_ms": self.rtt_ms, "egress": self.egress.stats})

    async def close(self) -> None:
        self._keep_awake(False)
        for t in self._tasks:
            t.cancel()
        for r in (self.active, self.speculative):
            if r is not None:
                r.cancel()
        self.audio.close()
        self.vision.close()
        if self.describer is not None:
            self.describer.close()
        self._asr_exec.shutdown(wait=False, cancel_futures=True)


def _p50(xs) -> float | None:
    xs = sorted(xs)
    return round(xs[len(xs) // 2], 3) if xs else None
