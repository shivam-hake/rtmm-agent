"""Offline component benchmarks (no server, deterministic, seconds to run).

* :func:`vad_suite`    - frame P/R/F1, onset latency, endpoint latency, false starts/min,
                         premature end-points; Silero vs energy VAD across noise types/SNRs.
* :func:`vision_suite` - keyframe filtering vs baselines: frames kept, CPU/frame, scene
                         recall (incl. sub-second scenes), image tokens per turn, and
                         grounded visual QA accuracy ("what is it now" / "what was before").
"""
from __future__ import annotations

import random
import time

import numpy as np

from rtagent.audio.vad import FRAME_SAMPLES, EnergyVAD, VADParams, VADStateMachine
from rtagent.config import Settings
from rtagent.llm.providers import GroundedVLM
from rtagent.memory import ConversationMemory
from rtagent.metrics import pct
from rtagent.vision.features import extract
from rtagent.vision.keyframes import (Commit, KeyframeSelector, Selection, VisualBuffer,
                                      image_tokens)

from .media import SR, mix_at_snr, noise, random_script, render_all, speech_mask
from .scenarios import grade

PHRASES = [
    "What color is the shape?", "How many shapes do you see?", "What shape is this?",
    "Can you tell me what is on the table, and whether it moved?", "What did you see before this?",
    "Describe everything in detail, please.", "Is the circle bigger than the square?",
    "Okay, now look at this one.", "Hmm, what about the object on the left?",
    "Tell me a short story about the yellow triangle.", "Wait, how many shapes are there?",
    "Thanks, that is all for now.",
]
CONDITIONS = [("clean", None, None), ("white", "white", 20), ("white", "white", 10), ("pink", "pink", 10),
              ("hum", "hum", 10), ("clicks", "clicks", 10), ("pink", "pink", 5)]


def _build_stream(voice, rng: random.Random, n_utts: int = 14):
    parts, labels, segs, pos = [], [], [], 0
    for i in range(n_utts):
        gap = np.zeros(int(SR * rng.uniform(0.6, 2.0)), dtype=np.float32)
        u = voice.say(rng.choice(PHRASES)).astype(np.float32)
        parts += [gap, u]
        m = np.repeat(speech_mask(u, 64), 64)
        lab = np.zeros(len(gap) + len(u), dtype=bool)
        lab[len(gap):len(gap) + len(m)] = m
        labels.append(lab)
        segs.append((pos + len(gap), pos + len(gap) + len(u)))
        pos += len(gap) + len(u)
    tail = np.zeros(SR, dtype=np.float32)
    return np.concatenate(parts + [tail]), np.concatenate(labels + [np.zeros(len(tail), bool)]), segs


def _run_vad(vad, x: np.ndarray, params: VADParams):
    sm = VADStateMachine(params)
    probs, events = [], []
    xf = x.astype(np.float32) / 32768.0
    t0 = time.perf_counter()
    for i in range(0, len(xf) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        p = vad(xf[i:i + FRAME_SAMPLES])
        probs.append(p)
        for kind, s in sm.process(p, i):
            events.append((kind, s, i + FRAME_SAMPLES))   # (kind, marked sample, emission sample)
    us = (time.perf_counter() - t0) / max(1, len(probs)) * 1e6
    return np.array(probs), events, us


def vad_suite(voice, vads: dict, seed: int = 0, streams: int = 3) -> dict:
    params = VADParams()
    out: dict = {"params": params.__dict__, "conditions": []}
    for cname, nkind, snr in CONDITIONS:
        for vname, make in vads.items():
            agg = {"tp": 0, "fp": 0, "fn": 0, "onset": [], "endpoint": [], "missed": 0, "utts": 0,
                   "premature": 0, "false_starts": 0, "noise_minutes": 0.0, "us": []}
            for k in range(streams):
                rng = random.Random(seed * 100 + k)
                x, lab, segs = _build_stream(voice, rng)
                speech_rms = np.sqrt(np.mean(x[lab] ** 2))
                if nkind:
                    x = mix_at_snr(x, noise(nkind, len(x), np.random.default_rng(k)), snr, speech_rms)
                vad = make()
                probs, events, us = _run_vad(vad, x.astype(np.int16), params)
                agg["us"].append(us)
                flab = lab[: len(probs) * FRAME_SAMPLES].reshape(len(probs), FRAME_SAMPLES).mean(1) > 0.5
                pred = probs >= params.threshold
                agg["tp"] += int((pred & flab).sum())
                agg["fp"] += int((pred & ~flab).sum())
                agg["fn"] += int((~pred & flab).sum())
                starts = [e for e in events if e[0] == "start"]
                ends = [e for e in events if e[0] == "end"]
                for on, off in segs:
                    agg["utts"] += 1
                    st = [e for e in starts if on - 0.15 * SR <= e[1] <= off]
                    if not st:
                        agg["missed"] += 1
                        continue
                    agg["onset"].append((st[0][2] - on) / SR * 1000)
                    en = [e for e in ends if e[2] >= off - 0.05 * SR]
                    agg["premature"] += sum(1 for e in ends if on < e[1] < off - 0.25 * SR)
                    if en:
                        agg["endpoint"].append((en[0][2] - off) / SR * 1000)
                # noise-only false starts
                if nkind:
                    nz = mix_at_snr(np.zeros(SR * 30, np.float32), noise(nkind, SR * 30, np.random.default_rng(99 + k)),
                                    snr, speech_rms)
                    _, ev2, _ = _run_vad(make(), nz, params)
                    agg["false_starts"] += sum(1 for e in ev2 if e[0] == "start")
                    agg["noise_minutes"] += 0.5
            prec = agg["tp"] / max(1, agg["tp"] + agg["fp"])
            rec = agg["tp"] / max(1, agg["tp"] + agg["fn"])
            out["conditions"].append({
                "condition": f"{cname}" + (f"@{snr}dB" if snr is not None else ""), "vad": vname,
                "frame_precision": round(prec, 4), "frame_recall": round(rec, 4),
                "frame_f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
                "utterance_detection": round(1 - agg["missed"] / agg["utts"], 4),
                "onset_latency_ms": pct(agg["onset"]), "endpoint_latency_ms": pct(agg["endpoint"]),
                "premature_endpoints_per_utt": round(agg["premature"] / agg["utts"], 4),
                "false_starts_per_min": round(agg["false_starts"] / agg["noise_minutes"], 2) if agg["noise_minutes"] else None,
                "cpu_us_per_frame": round(float(np.mean(agg["us"])), 1),
            })
    return out


# ============================================================================ vision
def _kf(buf: VisualBuffer, jpeg: bytes, ms: float, feats=None):
    f = feats or extract(jpeg)
    return buf.make_keyframe(Commit(jpeg, ms, f, 1.0, "baseline"), with_thumb=False)


def vision_suite(seed: int = 0, n_scripts: int = 8, duration: float = 60.0, fps: float = 5.0,
                 queries_per_script: int = 30) -> dict:
    s = Settings()
    vlm = GroundedVLM(s)
    methods = ["keyframe (ours)", "uniform 1 fps", "uniform 0.5 fps", "latest frame only", "all frames (12 s)"]
    agg = {m: {"kept": 0, "frames": 0, "cpu_ms": [], "scenes": 0, "scene_hit": 0, "short": 0, "short_hit": 0,
               "tokens": [], "qa": {"current": [], "before": []}} for m in methods}
    for k in range(n_scripts):
        sc = random_script(duration, seed * 1000 + k, fps=fps)
        frames = render_all(sc)
        rng = random.Random(k)
        # ------------- run the online filters once over the whole stream
        sel = KeyframeSelector(s.vision_novelty_threshold, s.vision_settle_ms,
                               s.vision_min_keyframe_interval_ms, s.vision_heartbeat_s)
        ours = VisualBuffer(64, s.vision_target_long_side, s.vision_jpeg_quality, s.vision_lookback_s)
        feats, commits = [], []
        for t, j in frames:
            t0 = time.perf_counter()
            f = extract(j)
            c = sel.process(j, t * 1000, f)
            agg["keyframe (ours)"]["cpu_ms"].append((time.perf_counter() - t0) * 1000)
            feats.append(f)
            commits.append(c)
        kept = {"keyframe (ours)": [i for i, c in enumerate(commits) if c is not None],
                "uniform 1 fps": [i for i in range(len(frames)) if i % int(fps) == 0],
                "uniform 0.5 fps": [i for i in range(len(frames)) if i % int(2 * fps) == 0],
                "latest frame only": [],     # captured at prompt time only
                "all frames (12 s)": list(range(len(frames)))}
        for m in methods:
            a = agg[m]
            a["frames"] += len(frames)
            a["kept"] += len(kept[m]) if m != "latest frame only" else 0
            for scn in sc.scenes:
                idx = [i for i in kept[m] if scn.start <= frames[i][0] < scn.end]
                hit = bool(idx)
                a["scenes"] += 1
                a["scene_hit"] += hit
                if scn.end - scn.start < 1.0:
                    a["short"] += 1
                    a["short_hit"] += hit
        # ------------- grounded visual QA at random query times
        kf_cache: dict[tuple[str, int], object] = {}
        for _ in range(queries_per_script):
            qtype = rng.choice(["current", "before"])
            si = rng.randrange(1, len(sc.scenes))
            scn = sc.scenes[si]
            if scn.end - scn.start < 0.9:
                continue
            t_end = rng.uniform(scn.start + 0.6, scn.end - 0.1)
            n = int(t_end * fps)          # frames received so far
            if n < 2:
                continue
            prev_scene = sc.scenes[si - 1]
            truth = scn.objects if qtype == "current" else prev_scene.objects
            keys = [w for o in truth for w in (o.color, o.shape)]
            q = "What do you see right now?" if qtype == "current" else "What did you see before this?"
            for m in methods:
                if m == "keyframe (ours)":
                    buf = VisualBuffer(64, s.vision_target_long_side, s.vision_jpeg_quality, s.vision_lookback_s)
                    for i in kept[m]:
                        if i < n:
                            key = (m, i)
                            if key not in kf_cache:
                                kf_cache[key] = ours.make_keyframe(commits[i], with_thumb=False)
                            buf.add(kf_cache[key])
                    buf.note_frame(frames[n - 1][1], frames[n - 1][0] * 1000, feats[n - 1])
                    selection = buf.select((t_end - 2) * 1000, t_end * 1000, s.vision_max_frames_per_turn,
                                           s.vision_token_budget)
                else:
                    if m == "latest frame only":
                        idx = [n - 1]
                    elif m == "all frames (12 s)":
                        idx = [i for i in range(n) if frames[i][0] >= t_end - 12]
                    else:
                        idx = [i for i in kept[m] if i < n][-s.vision_max_frames_per_turn:]
                    kfs = []
                    for i in idx:
                        key = (m, i)
                        if key not in kf_cache:
                            kf_cache[key] = _kf(ours, frames[i][1], frames[i][0] * 1000, feats[i])
                        kfs.append(kf_cache[key])
                    native = m == "all frames (12 s)"
                    toks = sum(image_tokens(640, 480) if native else k_.tokens for k_ in kfs)
                    selection = Selection(frames=kfs, tokens=toks)
                msgs = ConversationMemory().build(q, selection, t_end * 1000)
                ans = vlm.compose(msgs)
                agg[m]["qa"][qtype].append(grade(ans, keys))
                agg[m]["tokens"].append(selection.tokens)
    out = {"fps": fps, "scripts": n_scripts, "duration_s": duration, "methods": []}
    for m in methods:
        a = agg[m]
        out["methods"].append({
            "method": m,
            "frames_kept_pct": round(100 * a["kept"] / max(1, a["frames"]), 2),
            "kept_per_min": round(a["kept"] / (n_scripts * duration / 60), 2),
            "cpu_ms_per_frame": pct(a["cpu_ms"]) if a["cpu_ms"] else None,
            "scene_recall": round(a["scene_hit"] / max(1, a["scenes"]), 4),
            "short_scene_recall": round(a["short_hit"] / max(1, a["short"]), 4),
            "image_tokens_per_turn": pct(a["tokens"]),
            "qa_current_acc": round(float(np.mean(a["qa"]["current"])), 4),
            "qa_before_acc": round(float(np.mean(a["qa"]["before"])), 4),
            "qa_n": len(a["qa"]["current"]) + len(a["qa"]["before"]),
        })
    return out
