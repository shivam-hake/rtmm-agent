"""End-to-end scenarios driven through the real server over WebSocket.

* :func:`dialogue`   - multi-turn visual Q&A; per turn: TTFAB (ground-truth end of
  speech -> first audio byte at the client), server latency breakdown, ASR
  correctness and visual-verbal accuracy against the rendered scene.
* :func:`bargein`    - interrupt a long answer mid-playback; onset -> cancel latency,
  stale audio after cancel, and the follow-up answer.
* :func:`false_bargein` - noise bursts / residual echo during playback must NOT cancel.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re

import numpy as np

from .client import BenchClient
from .media import SceneSpec, VideoScript, mix_at_snr, noise, random_objects, render

NUM = ["zero", "one", "two", "three", "four", "five"]
SYN = {"purple": ["purple", "violet"], "square": ["square", "rectangle", "box", "cube"],
       "circle": ["circle", "round", "disc", "ball", "dot"], "triangle": ["triangle", "triangular"],
       "orange": ["orange"], "yellow": ["yellow"], "green": ["green"], "blue": ["blue"], "red": ["red"],
       "one": ["one", "1", "single"], "two": ["two", "2"], "three": ["three", "3"]}

QUESTIONS = {
    "color": "What color is the shape?",
    "count": "How many shapes do you see?",
    "shape": "What shape is this?",
    "what": "What do you see right now?",
    "change_mid": "What do you see right now?",
    "before": "What did you see before this?",
    "memory": "What did I ask you before?",
}


def expected(kind: str, now: list, prev: list, prev_q: str) -> list[str]:
    if kind == "color":
        return [o.color for o in now]
    if kind == "count":
        return [NUM[len(now)]]
    if kind == "shape":
        return sorted({o.shape for o in now})
    if kind in ("what", "change_mid"):
        return [w for o in now for w in (o.color, o.shape)]
    if kind == "before":
        return [w for o in prev for w in (o.color, o.shape)]
    if kind == "memory":
        return [w for w in re.findall(r"[a-z]+", prev_q.lower()) if w in ("color", "many", "shape", "see")][:1]
    raise ValueError(kind)


def grade(text: str, keys: list[str]) -> bool:
    t = text.lower()
    return all(any(re.search(rf"\b{re.escape(s)}", t) for s in SYN.get(k, [k])) for k in keys)


def norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z']+", s.lower())


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return float(d[len(h)]) / max(1, len(r))


USER_PHRASES = list(dict.fromkeys(list(QUESTIONS.values()) + [
    "Describe everything in detail, please.", "Wait, how many shapes are there?", "Stop. What color is the shape?"]))


def warm(voice) -> None:
    """Synthesise every user phrase up front so the client's event loop never stalls."""
    for q in USER_PHRASES:
        voice.say(q)


class Director:
    """Live 'camera': renders the current scene; scenes change on command."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.script = VideoScript([SceneSpec(0.0, 1e9, random_objects(self.rng))], seed=seed)
        self.clock = None

    @property
    def now(self):
        return self.script.scenes[-1].objects

    @property
    def prev(self):
        return self.script.scenes[-2].objects if len(self.script.scenes) > 1 else []

    def show(self, t: float, objs=None) -> None:
        objs = objs or random_objects(self.rng, avoid=sorted(o.phrase() for o in self.now))
        self.script.scenes[-1].end = t
        self.script.scenes.append(SceneSpec(t, 1e9, objs))

    def frame(self, t: float) -> bytes:
        return render(self.script, t)


async def _first_audio(c: BenchClient, gen: int, timeout: float = 15) -> float | None:
    end = asyncio.get_running_loop().time() + timeout
    while gen not in c.first_audio:
        if asyncio.get_running_loop().time() > end or gen <= c.cancelled_gen:
            return None
        await asyncio.sleep(0.002)
    return c.first_audio[gen]


async def _turn(c: BenchClient, d: Director, voice, kind: str, prev_q: str) -> dict:
    q = QUESTIONS[kind]
    if kind == "before":
        d.show(c.elapsed())
        await asyncio.sleep(2.0)
        d.show(c.elapsed())
        await asyncio.sleep(1.6)
    elif kind != "memory":
        d.show(c.elapsed())
        await asyncio.sleep(d.rng.uniform(1.2, 2.4))
    speech = voice.say(q)
    if kind == "change_mid":   # the view changes while the user is talking
        async def later():
            await asyncio.sleep(0.35 * len(speech) / 16000)
            d.show(c.elapsed())
        asyncio.create_task(later())
    u = await c.say(speech, hint=q)
    exp = expected(kind, d.now, d.prev, prev_q)
    ev = await c.wait_for(lambda t, m: m.get("type") == "response_start" and t >= u.start_wall, 10)
    row = {"kind": kind, "question": q, "expected": exp}
    if ev is None:
        row.update(ok=False, error="no response")
        return row
    gen = ev[1]["gen"]
    fa = await _first_audio(c, gen)
    await c.wait_for(lambda t, m: m.get("type") == "response_end" and m.get("gen") == gen, 30)
    await c.wait_playback_end(gen)
    text = c.response_text(gen)
    tr = [m for _, m in c.events if m.get("type") == "transcript" and m.get("final")]
    met = [m["turn"] for _, m in c.events if m.get("type") == "metrics" and m["turn"]["gen"] == gen]
    row.update(ok=fa is not None, gen=gen, ttfab_ms=round(fa - u.end_wall, 1) if fa else None,
               answer=text, correct=grade(text, exp), transcript=tr[-1]["text"] if tr else "",
               wer=wer(q, tr[-1]["text"]) if tr else 1.0, server=met[0] if met else {},
               speech_ms=round(u.end_wall - u.start_wall))
    return row


async def dialogue(url: str, voice, seed: int, turns: int, fps: float = 5.0) -> list[dict]:
    warm(voice)
    rng = random.Random(seed)
    rows: list[dict] = []
    async with BenchClient(url, fps=fps, seed=seed) as c:
        d = Director(seed)
        c.video_source = d.frame
        await asyncio.sleep(1.0)
        prev_q = ""
        for k in range(turns):
            kinds = ["color", "count", "shape", "what", "change_mid", "before"] + (["memory"] if k else [])
            kind = rng.choice(kinds)
            row = await _turn(c, d, voice, kind, prev_q)
            row["session_turn"] = k + 1
            rows.append(row)
            prev_q = row["question"]
            # BENCH_TURN_GAP_S paces turns for rate-limited hosted APIs (e.g. Groq's free tier)
            await asyncio.sleep(float(os.getenv("BENCH_TURN_GAP_S", "0.5")))
        await asyncio.sleep(1.2)                      # let one more stats message arrive
        if os.getenv("BENCH_DUMP_EVENTS"):           # debugging: every message the client received
            with open(os.getenv("BENCH_DUMP_EVENTS"), "a", encoding="utf-8") as fh:
                for t, m in c.events:
                    if m.get("type") not in ("stats", "keyframe"):
                        fh.write(json.dumps({"t": round(t - c.t0_wall), **m}) + "\n")
        stats = next((m for _, m in reversed(c.events) if m.get("type") == "stats"), None)
        if rows and stats:
            rows[-1]["session_stats"] = {"session": stats.get("session"), "describer": stats.get("describer")}
    return rows


async def bargein(url: str, voice, seed: int, trials: int, fps: float = 5.0) -> list[dict]:
    warm(voice)
    rng = random.Random(seed)
    rows: list[dict] = []
    async with BenchClient(url, fps=fps, seed=seed) as c:
        d = Director(seed)
        c.video_source = d.frame
        await asyncio.sleep(1.0)
        for k in range(trials):
            d.show(c.elapsed())
            await asyncio.sleep(1.5)
            u = await c.say(voice.say("Describe everything in detail, please."), hint="Describe everything in detail, please.")
            ev = await c.wait_for(lambda t, m: m.get("type") == "response_start" and t >= u.start_wall, 10)
            if ev is None:
                rows.append({"ok": False, "error": "no response"})
                continue
            gen = ev[1]["gen"]
            if await _first_audio(c, gen) is None:
                rows.append({"ok": False, "error": "no audio"})
                continue
            talk = rng.uniform(0.6, 2.0)
            await asyncio.sleep(talk)
            q2 = rng.choice(["Wait, how many shapes are there?", "Stop. What color is the shape?"])
            exp = expected("count" if "many" in q2 else "color", d.now, d.prev, "")
            say_task = asyncio.create_task(c.say(voice.say(q2), hint=q2))
            while c.utt is None or c.utt.start_wall is None:
                await asyncio.sleep(0.001)
            onset = c.utt.start_wall
            stale_before = c.stale_after_cancel
            cev = await c.wait_for(lambda t, m: m.get("type") == "cancel" and m.get("gen") == gen, 3)
            u2 = await say_task
            row = {"ok": cev is not None, "gen": gen, "talk_before_s": round(talk, 2), "question": q2}
            if cev is not None:
                t_cancel, msg = cev
                row.update(cancel_latency_ms=round(t_cancel - onset, 1),
                           detect_ms=round(msg["detect_ms"] - onset, 1),
                           server_exec_ms=round(t_cancel - msg["detect_ms"], 1))
            ev2 = await c.wait_for(lambda t, m: m.get("type") == "response_start" and m["gen"] > gen, 10)
            if ev2:
                g2 = ev2[1]["gen"]
                fa = await _first_audio(c, g2)
                await c.wait_for(lambda t, m: m.get("type") == "response_end" and m.get("gen") == g2, 30)
                await c.wait_playback_end(g2)
                ans = c.response_text(g2)
                row.update(followup_ttfab_ms=round(fa - u2.end_wall, 1) if fa else None,
                           followup_answer=ans, followup_correct=grade(ans, exp))
            row["stale_frames_after_cancel"] = c.stale_after_cancel - stale_before
            rows.append(row)
            await asyncio.sleep(0.5)
    return rows


async def false_bargein(url: str, voice, seed: int, trials: int, echo_db: float | None) -> list[dict]:
    """Play a long answer, then inject non-speech transients (+ optional residual echo)."""
    warm(voice)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    async with BenchClient(url, fps=2, seed=seed, echo_db=echo_db) as c:
        d = Director(seed)
        c.video_source = d.frame
        await asyncio.sleep(1.0)
        for k in range(trials):
            u = await c.say(voice.say("Describe everything in detail, please."))
            ev = await c.wait_for(lambda t, m: m.get("type") == "response_start" and t >= u.start_wall, 10)
            if ev is None:
                continue
            gen = ev[1]["gen"]
            await _first_audio(c, gen)
            await asyncio.sleep(0.8)
            kind = ["clicks", "white", "hum"][k % 3]
            burst = noise(kind, int(16000 * 0.4), rng)
            burst = burst / (np.abs(burst).max() + 1e-9) * 32768 * 10 ** (-12 / 20)   # loud: -12 dBFS peak
            await c.say(burst.astype(np.float32))
            cancelled = await c.wait_for(lambda t, m: m.get("type") == "cancel" and m.get("gen") == gen, 1.5)
            rows.append({"noise": kind, "echo_db": echo_db, "false_cancel": cancelled is not None})
            if cancelled is None:   # stop the long answer before the next trial
                await c.ws.send('{"type":"stop"}')
                await c.wait_for(lambda t, m: m.get("type") == "cancel" and m.get("gen") == gen, 3)
            await asyncio.sleep(0.5)
    return rows
