"""Benchmark runner.

    python -m bench.run --profile local                      # all suites, spawns the server
    python -m bench.run --profile ttft300 --suites dialogue --env RTA_GROUNDED_TTFT_MS=300
    python -m bench.run --url ws://host:8000/ws --suites dialogue,bargein

Writes bench/results/<profile>/results.json; ``python -m bench.report`` renders
RESULTS.md and charts from every profile directory.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from rtagent.config import ROOT, Settings
from rtagent.metrics import pct
from rtagent.server import enable_hi_res_timer

RESULTS = ROOT / "bench" / "results"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProc:
    def __init__(self, env: dict[str, str], log_path: Path):
        self.port = free_port()
        self.env = {**os.environ, **env, "RTA_HOST": "127.0.0.1", "RTA_PORT": str(self.port)}
        self.log_path = log_path

    def __enter__(self):
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen([sys.executable, "-m", "rtagent"], env=self.env, cwd=str(ROOT),
                                  stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=2) as r:
                    h = json.loads(r.read())
                    if h.get("ok"):
                        self.health = h
                        return self
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError(f"server exited, see {self.log_path}")
                time.sleep(0.5)
        raise TimeoutError("server did not become healthy")

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def __exit__(self, *exc):
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def user_voice(models_dir: str):
    from rtagent.tts import PiperTTS, SynthTTS
    from .media import Voice
    d = Path(models_dir) / "vits-piper-en_US-lessac-medium"
    return Voice(PiperTTS(d) if d.exists() else SynthTTS())


def _sum_counters(dicts: list[dict]) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
    return out


def summarize_dialogue(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    by_kind: dict[str, list[bool]] = {}
    for r in ok:
        by_kind.setdefault(r["kind"], []).append(bool(r["correct"]))
    srv = lambda k: pct([r["server"].get(k) for r in ok if r.get("server")])  # noqa: E731
    ttfab = [r["ttfab_ms"] for r in ok if r["ttfab_ms"] is not None]
    return {
        "turns": len(rows), "responded": len(ok),
        "ttfab_ms": pct(ttfab),
        "ttfab_under_500ms": round(float(np.mean([t < 500 for t in ttfab])), 4) if ttfab else None,
        "accuracy": round(float(np.mean([r["correct"] for r in ok])), 4) if ok else None,
        "accuracy_by_kind": {k: {"acc": round(float(np.mean(v)), 3), "n": len(v)} for k, v in sorted(by_kind.items())},
        "asr_wer": round(float(np.mean([r["wer"] for r in ok])), 4) if ok else None,
        "speculative_hit_rate": round(float(np.mean([bool(r["server"].get("speculative")) for r in ok if r.get("server")])), 3) if ok else None,
        "server": {k: srv(k) for k in ("server_ttfab_ms", "endpoint_wait_ms", "asr_finalize_ms",
                                        "pipeline_start_rel_end_ms", "route_wait_ms", "llm_ttft_ms",
                                        "first_chunk_ms", "tts_first_ms", "image_tokens",
                                        "naive_image_tokens", "frames")},
        # server counters summed over sessions: how many speculative starts were thrown away
        "session_counters": _sum_counters([r["session_stats"]["session"] for r in rows if r.get("session_stats")]),
        "describer_counters": _sum_counters([r["session_stats"]["describer"] for r in rows
                                             if (r.get("session_stats") or {}).get("describer")]),
        # caption-ahead: share of turns answered by the fast text model, and per-route TTFAB/accuracy
        "routes": {rt: {"n": len(g), "ttfab_ms": pct([r["ttfab_ms"] for r in g if r["ttfab_ms"] is not None]),
                        "accuracy": round(float(np.mean([r["correct"] for r in g])), 4)}
                   for rt in ("text", "vision")
                   if (g := [r for r in ok if (r.get("server") or {}).get("route", "vision") == rt])},
    }


def summarize_bargein(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("cancel_latency_ms") is not None]
    lat = [r["cancel_latency_ms"] for r in ok]
    return {
        "trials": len(rows), "cancelled": len(ok),
        "cancel_latency_ms": pct(lat),
        "under_150ms": round(float(np.mean([x < 150 for x in lat])), 4) if lat else None,
        "detect_ms": pct([r["detect_ms"] for r in ok]),
        "server_exec_ms": pct([r["server_exec_ms"] for r in ok]),
        "stale_frames_after_cancel": int(sum(r.get("stale_frames_after_cancel", 0) for r in rows)),
        "followup_ttfab_ms": pct([r.get("followup_ttfab_ms") for r in rows]),
        "followup_accuracy": round(float(np.mean([r.get("followup_correct", False) for r in rows])), 4) if rows else None,
    }


def summarize_false(rows: list[dict]) -> dict:
    out: dict = {"trials": len(rows), "false_cancel_rate": round(float(np.mean([r["false_cancel"] for r in rows])), 4) if rows else None}
    for kind in sorted({r["noise"] for r in rows}):
        rs = [r["false_cancel"] for r in rows if r["noise"] == kind]
        out[kind] = {"n": len(rs), "false_cancels": int(sum(rs))}
    return out


async def online(url: str, a, models_dir: str) -> dict:
    from . import scenarios
    voice = user_voice(models_dir)
    res: dict = {}
    suites = a.suites.split(",")
    if "dialogue" in suites:
        rows = []
        sessions = max(1, a.turns // a.turns_per_session)
        for k in range(sessions):
            rows += await scenarios.dialogue(url, voice, seed=a.seed + k, turns=a.turns_per_session, fps=a.fps)
            print(f"  dialogue session {k + 1}/{sessions}: {len(rows)} turns", flush=True)
        res["dialogue"] = {"rows": rows, "summary": summarize_dialogue(rows)}
        print("  ", json.dumps(res["dialogue"]["summary"]["ttfab_ms"]), "acc", res["dialogue"]["summary"]["accuracy"])
    if "bargein" in suites:
        rows = await scenarios.bargein(url, voice, seed=a.seed, trials=a.trials, fps=a.fps)
        res["bargein"] = {"rows": rows, "summary": summarize_bargein(rows)}
        print("  ", json.dumps(res["bargein"]["summary"]["cancel_latency_ms"]))
    if "false_bargein" in suites:
        rows = []
        for echo in (None, -30.0):
            rows += await scenarios.false_bargein(url, voice, seed=a.seed, trials=a.false_trials, echo_db=echo)
        res["false_bargein"] = {"rows": rows, "summary": summarize_false(rows)}
        print("  ", json.dumps(res["false_bargein"]["summary"]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="local")
    ap.add_argument("--suites", default="vad,vision,dialogue,bargein,false_bargein")
    ap.add_argument("--url", default=None, help="use a running server instead of spawning one")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the spawned server")
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--turns-per-session", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--false-trials", type=int, default=6)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    enable_hi_res_timer()
    env = dict(e.split("=", 1) for e in a.env)
    settings = Settings.from_env(**{k[4:].lower(): type(getattr(Settings, k[4:].lower()))(v)
                                    for k, v in env.items() if k.startswith("RTA_")})
    out_dir = RESULTS / a.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    result.update({"profile": a.profile, "env": env, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "machine": {"platform": platform.platform(), "python": platform.python_version(),
                               "cpu": platform.processor(), "cores": os.cpu_count()},
                   "args": vars(a)})
    suites = a.suites.split(",")
    if "vad" in suites:
        from rtagent.audio.vad import EnergyVAD, SileroVAD
        from .offline import vad_suite
        print("[vad] running", flush=True)
        vads = {"energy": EnergyVAD}
        sp = Path(settings.models_dir) / "silero_vad.onnx"
        if sp.exists():
            proto = SileroVAD(sp)
            vads = {"silero": lambda: _clone(proto), **vads}
        result["vad"] = vad_suite(user_voice(settings.models_dir), vads, seed=a.seed)
    if "vision" in suites:
        from .offline import vision_suite
        print("[vision] running", flush=True)
        result["vision"] = vision_suite(seed=a.seed, fps=a.fps)
    if any(s in suites for s in ("dialogue", "bargein", "false_bargein")):
        if a.url:
            result.update(asyncio.run(online(a.url, a, settings.models_dir)))
        else:
            with ServerProc(env, out_dir / "server.log") as srv:
                result["engines"] = srv.health["engines"]
                print(f"[online] server up on {srv.url}: {srv.health['engines']}", flush=True)
                result.update(asyncio.run(online(srv.url, a, settings.models_dir)))
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}")
    return 0


def _clone(proto):
    from rtagent.audio.vad import SileroVAD
    v = SileroVAD.__new__(SileroVAD)
    v.sess, v._sr = proto.sess, proto._sr
    v.reset()
    return v


if __name__ == "__main__":
    sys.exit(main())
