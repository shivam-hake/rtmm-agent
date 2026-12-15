"""Record a reproducible demo video of a live session (no webcam/mic needed).

A scripted user (Piper "lessac" voice) talks to the real server over WebSocket
while a synthetic camera shows coloured objects.  Everything shown is captured
from the live run: the camera frames that were sent, the user's mic audio, the
agent's audio exactly as the client played it (including the cut at barge-in),
transcripts, keyframes and per-turn latency messages.

    python scripts/record_demo.py                 # -> demo/demo.mp4 (+ demo/demo_events.json)
    python scripts/record_demo.py --url ws://localhost:8000/ws   # use a running server
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import textwrap
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.client import BenchClient, now_ms  # noqa: E402
from bench.run import ServerProc, user_voice  # noqa: E402
from bench.scenarios import Director, QUESTIONS, warm  # noqa: E402
from rtagent.config import Settings  # noqa: E402
from rtagent.server import enable_hi_res_timer  # noqa: E402

W, H, FPS = 1280, 720, 15
GAP_S = 0.0
BG, PANEL, LINE = (15, 17, 21), (23, 26, 33), (38, 43, 54)
FG, MUT, OK, WARN, BAD, ACC = (230, 233, 239), (139, 147, 167), (34, 197, 94), (245, 158, 11), (239, 68, 68), (96, 165, 250)


def font(size: int, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else
                 ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


async def session(url: str, voice) -> dict:
    warm(voice)
    async with BenchClient(url, fps=10, seed=7) as c:
        c.record = True
        d = Director(11)
        c.video_source = d.frame
        marks: list[dict] = []

        async def ask(q: str, kind: str, pre=None):
            if pre:
                await pre()
            speech = voice.say(q)
            if kind == "change_mid":
                async def later():
                    await asyncio.sleep(0.35 * len(speech) / 16000)
                    d.show(c.elapsed())
                asyncio.create_task(later())
            u = await c.say(speech, hint=q)
            ev = await c.wait_for(lambda t, m: m.get("type") == "response_start" and t >= u.start_wall, 10)
            gen = ev[1]["gen"]
            while gen not in c.first_audio:
                await asyncio.sleep(0.005)
            marks.append({"kind": kind, "q": q, "start": u.start_wall, "end": u.end_wall, "gen": gen,
                          "first_audio": c.first_audio[gen]})
            return gen

        async def wait_done(gen):
            await c.wait_for(lambda t, m: m.get("type") == "response_end" and m.get("gen") == gen, 30)
            await c.wait_playback_end(gen)
            await asyncio.sleep(0.7 + GAP_S)    # GAP_S > 0 paces turns for free-tier rate limits

        async def new_scene(hold=1.6):
            d.show(c.elapsed())
            await asyncio.sleep(hold)

        await asyncio.sleep(1.5)
        await wait_done(await ask(QUESTIONS["what"], "what", lambda: new_scene()))
        await wait_done(await ask(QUESTIONS["count"], "count", lambda: new_scene()))
        await wait_done(await ask(QUESTIONS["change_mid"], "change_mid", lambda: new_scene(1.2)))
        await wait_done(await ask(QUESTIONS["before"], "before"))
        await wait_done(await ask(QUESTIONS["memory"], "memory"))
        # barge-in
        await new_scene(1.4)
        gen = await ask("Describe everything in detail, please.", "long")
        await asyncio.sleep(1.6)
        q2 = "Wait, how many shapes are there?"
        t = asyncio.create_task(c.say(voice.say(q2), hint=q2))
        while c.utt is None or c.utt.start_wall is None:
            await asyncio.sleep(0.001)
        onset = c.utt.start_wall
        cev = await c.wait_for(lambda t_, m: m.get("type") == "cancel" and m.get("gen") == gen, 3)
        u2 = await t
        marks.append({"kind": "bargein", "q": q2, "start": onset, "end": u2.end_wall,
                      "cancel": cev[0] if cev else None, "gen": gen})
        ev = await c.wait_for(lambda t_, m: m.get("type") == "response_start" and m["gen"] > gen, 10)
        g2 = ev[1]["gen"]
        while g2 not in c.first_audio:
            await asyncio.sleep(0.005)
        marks.append({"kind": "followup", "q": q2, "start": u2.start_wall, "end": u2.end_wall, "gen": g2,
                      "first_audio": c.first_audio[g2]})
        await wait_done(g2)
        await asyncio.sleep(0.8)
        return {"t0": c.t0_wall, "mic": np.concatenate(c.rec_mic), "out": np.concatenate(c.rec_out),
                "video": c.rec_video, "events": c.events, "marks": marks, "engines": c.hello,
                "first_audio": dict(c.first_audio)}


def compose(rec: dict, out_dir: Path) -> Path:
    import imageio_ffmpeg

    t0 = rec["t0"]
    mic, out = rec["mic"].astype(np.float32), rec["out"].astype(np.float32)
    n = min(len(mic), len(out))
    mix = np.clip(mic[:n] * 0.9 + out[:n] * 0.9, -32768, 32767).astype(np.int16)
    wav = out_dir / "demo.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(mix.tobytes())
    dur = n / 16000
    video = [(t - t0, Image.open(io.BytesIO(j)).convert("RGB")) for t, j in rec["video"]]
    events = [(t - t0, m) for t, m in rec["events"]]
    marks = rec["marks"]
    f_big, f_mid, f_sm, f_b = font(30, True), font(17), font(14), font(17, True)
    env_mic = np.abs(mic[:n]).reshape(-1, 160).max(1) / 32768     # 10 ms envelope
    env_out = np.abs(out[:n]).reshape(-1, 160).max(1) / 32768
    path = out_dir / "demo.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (W, H), fps=FPS, quality=7, macro_block_size=8,
                                         audio_path=str(wav), audio_codec="aac", output_params=["-shortest"])
    writer.send(None)
    thumbs: dict[int, Image.Image] = {}
    vi = 0
    for fi in range(int(dur * FPS)):
        tm = fi / FPS * 1000
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((24, 16), "Real-time multimodal voice agent - live session recording", fill=FG, font=font(22, True))
        eng = rec["engines"]
        vlm = (f"VLM {eng['vlm']} (describes keyframes in background) · answers {eng['answer']}"
               if eng.get("answer") else f"VLM {eng['vlm']}")
        dr.text((24, 46), f"VAD {eng['vad']} · ASR {eng['asr']} · {vlm} · TTS {eng['tts']} · "
                          f"WebSocket, 20 ms PCM16 + JPEG @10 fps", fill=MUT, font=f_sm)
        # camera
        while vi + 1 < len(video) and video[vi + 1][0] <= tm:
            vi += 1
        if video and video[vi][0] <= tm:
            dr.rectangle([22, 78, 22 + 642, 78 + 482], outline=LINE, width=2)
            im.paste(video[vi][1].resize((640, 480)), (23, 79))
        dr.text((30, 86), "camera (synthetic)", fill=FG, font=f_sm)
        # state pills
        k = int(tm / 10)
        user_on = k < len(env_mic) and env_mic[max(0, k - 5):k + 1].max() > 0.03
        agent_on = k < len(env_out) and env_out[max(0, k - 5):k + 1].max() > 0.01
        recent_cancel = [t for t, m in events if m.get("type") == "cancel" and 0 <= tm - t < 1200]
        x = 700
        for label, on, col in (("USER SPEAKING", user_on, OK), ("AGENT SPEAKING", agent_on, ACC),
                               ("BARGE-IN: CANCELLED", bool(recent_cancel), BAD)):
            wdt = dr.textlength(label, font=f_sm) + 24
            dr.rounded_rectangle([x, 80, x + wdt, 106], 12, fill=col if on else LINE)
            dr.text((x + 12, 84), label, fill=(10, 10, 10) if on else MUT, font=f_sm)
            x += wdt + 10
        # chat log
        dr.rounded_rectangle([690, 118, W - 22, 470], 10, fill=PANEL)
        lines: list[tuple[str, tuple]] = []
        texts: dict[int, list[str]] = {}
        cancel_at = {m["gen"]: t for t, m in events if m.get("type") == "cancel"}
        cancelled = {g for g, t in cancel_at.items() if t <= tm}
        for t, m in events:
            if t > tm:
                break
            if m.get("type") == "transcript" and m.get("final") and m.get("text"):
                lines.append(("You: " + m["text"], (147, 197, 253)))
            elif m.get("type") == "response_start":
                texts[m["gen"]] = []
                lines.append((f"__gen{m['gen']}", FG))
            elif m.get("type") == "assistant_text" and m["gen"] in texts:
                # reveal each chunk when its audio starts playing; never text the user did not hear
                fa = rec["first_audio"].get(m["gen"])
                at = fa - t0 + m.get("offset_ms", 0) if fa else None
                if at is not None and at <= tm and at < cancel_at.get(m["gen"], 1e18):
                    texts[m["gen"]].append(m["text"])
        rendered = []
        for txt, col in lines:
            if txt.startswith("__gen"):
                g = int(txt[5:])
                body = " ".join(texts.get(g, []))
                if not body:
                    continue
                txt = "Agent: " + body + ("  [interrupted]" if g in cancelled else "")
                col = (226, 232, 240) if g not in cancelled else (252, 165, 165)
            for ln in textwrap.wrap(txt, 62):
                rendered.append((ln, col))
        y = 130
        for ln, col in rendered[-15:]:
            dr.text((704, y), ln, fill=col, font=f_mid)
            y += 22
        # latency panel
        dr.rounded_rectangle([690, 480, W - 22, 600], 10, fill=PANEL)
        done = [m for m in marks if m.get("first_audio") and m["first_audio"] - t0 <= tm]
        if done:
            m = done[-1]
            ttfab = m["first_audio"] - m["end"]
            dr.text((704, 488), "TTFAB (end of speech → first audio byte)", fill=MUT, font=f_sm)
            dr.text((704, 508), f"{ttfab:.0f} ms", fill=OK if ttfab < 500 else BAD, font=f_big)
            met = [mm["turn"] for t, mm in events if mm.get("type") == "metrics" and mm["turn"]["gen"] == m["gen"]]
            if met:
                s = met[0]
                dr.text((704, 552), f"endpoint {s['endpoint_wait_ms']:.0f} · spec. start {s['pipeline_start_rel_end_ms']:.0f}"
                                    f" · VLM {s['first_chunk_ms'] or 0:.0f} · TTS {s['tts_first_ms'] or 0:.0f} ms", fill=FG, font=f_sm)
                dr.text((704, 572), f"{s['frames']} frame{'s' if s['frames'] != 1 else ''} → {s['image_tokens']} image tokens "
                                    f"(all frames: {s['naive_image_tokens']})", fill=FG, font=f_sm)
        bi = [m for m in marks if m["kind"] == "bargein" and m.get("cancel") and m["cancel"] - t0 <= tm]
        if bi:
            lat = bi[-1]["cancel"] - bi[-1]["start"]
            dr.text((1000, 488), "barge-in onset → cancel", fill=MUT, font=f_sm)
            dr.text((1000, 508), f"{lat:.0f} ms", fill=OK if lat < 150 else BAD, font=f_big)
        # keyframes
        dr.text((24, 568), "keyframes kept by the visual buffer", fill=MUT, font=f_sm)
        kfs = [(t, m) for t, m in events if m.get("type") == "keyframe" and t <= tm][-8:]
        for i, (t, m) in enumerate(kfs):
            if m["id"] not in thumbs:
                thumbs[m["id"]] = Image.open(io.BytesIO(base64.b64decode(m["thumb"]))).convert("RGB").resize((72, 54))
            im.paste(thumbs[m["id"]], (24 + i * 80, 588))
        # waveform timeline (last 8 s)
        dr.rectangle([22, 652, W - 22, 708], fill=PANEL)
        span = 800
        xs = np.linspace(24, W - 24, span)
        for j in range(span):
            kk = k - span + j
            if 0 <= kk < len(env_mic):
                a, b = env_mic[kk] * 26, env_out[kk] * 26
                if a > 0.3:
                    dr.line([(xs[j], 680 - a), (xs[j], 680 + a)], fill=OK)
                if b > 0.3:
                    dr.line([(xs[j], 680 - b), (xs[j], 680 + b)], fill=ACC)
        dr.text((W - 250, 630), "mic (user)", fill=OK, font=f_sm)
        dr.text((W - 150, 630), "agent playback", fill=ACC, font=f_sm)
        writer.send(np.asarray(im, dtype=np.uint8).tobytes())
    writer.close()
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--out", default=str(ROOT / "demo"))
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VALUE for the spawned server, e.g. --env RTA_VLM=groq --env RTA_ANSWER_LLM=groq")
    ap.add_argument("--gap", type=float, default=0.0, help="extra seconds between turns (rate-limited APIs)")
    a = ap.parse_args()
    global GAP_S
    GAP_S = a.gap
    enable_hi_res_timer()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = Settings.from_env()
    voice = user_voice(s.models_dir)
    if a.url:
        rec = asyncio.run(session(a.url, voice))
    else:
        with ServerProc(dict(e.split("=", 1) for e in a.env), out / "server.log") as srv:
            rec = asyncio.run(session(srv.url, voice))
    summary = [{k: (round(v - rec["t0"]) if isinstance(v, float) and v > 1e12 else v) for k, v in m.items()}
               for m in rec["marks"]]
    for m, raw in zip(summary, rec["marks"]):
        if raw.get("first_audio"):
            m["ttfab_ms"] = round(raw["first_audio"] - raw["end"], 1)
        if raw.get("cancel"):
            m["bargein_ms"] = round(raw["cancel"] - raw["start"], 1)
    (out / "demo_events.json").write_text(json.dumps({"marks": summary, "events": [
        {"t_ms": round(t - rec["t0"]), **{k: v for k, v in m.items() if k != "thumb"}} for t, m in rec["events"]]}, indent=1))
    print(json.dumps(summary, indent=1))
    print("rendering video ...", flush=True)
    print("wrote", compose(rec, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
