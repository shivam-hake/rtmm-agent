"""Render docs/RESULTS.md and docs/img/*.png from bench/results/*/results.json.

    python -m bench.report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rtagent.config import ROOT  # noqa: E402

RES = ROOT / "bench" / "results"
DOCS = ROOT / "docs"
IMG = DOCS / "img"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150})


def load() -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(RES.glob("*/results.json"))}


def _ref(ax, x=None, y=None, label=""):
    if y is not None:
        ax.axhline(y, color=GRAY, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], y, f" {label}", va="bottom", ha="right", color=MUTED, fontsize=8)
    if x is not None:
        ax.axvline(x, color=GRAY, lw=1, ls="--")
        ax.text(x, ax.get_ylim()[1], f" {label}", va="top", ha="left", color=MUTED, fontsize=8)


def fig_ttfab(r: dict, name: str) -> str | None:
    rows = [x for x in r.get("dialogue", {}).get("rows", []) if x.get("ttfab_ms")]
    if not rows:
        return None
    vals = [x["ttfab_ms"] for x in rows]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    hi = max(700, int(max(vals)) + 100)
    step = 20 if hi <= 1000 else 250
    ax.hist(vals, bins=range(0 if hi > 1000 else 200, hi, step), color=BLUE, edgecolor="white", linewidth=2)
    ax.set_xlim(0 if hi > 1000 else 200, hi)
    _ref(ax, x=500, label="500 ms target")
    ax.set_xlabel("TTFAB, end of user speech → first audio byte at client (ms)")
    ax.set_ylabel("turns")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title(f"Client TTFAB per turn — {name} (n={len(vals)})", loc="left", fontsize=9)
    out = IMG / f"ttfab_{name}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out.name


def fig_breakdown(r: dict, name: str) -> str | None:
    s = r.get("dialogue", {}).get("summary", {}).get("server")
    if not s:
        return None
    stages = [("endpoint wait (VAD silence)", "endpoint_wait_ms"),
              ("speculative start (after end)", "pipeline_start_rel_end_ms"),
              ("VLM → first text chunk", "first_chunk_ms"),
              ("TTS first chunk", "tts_first_ms"),
              ("server TTFAB", "server_ttfab_ms")]
    labels = [a for a, k in stages if s.get(k, {}).get("n")]
    vals = [s[k]["p50"] for a, k in stages if s.get(k, {}).get("n")]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.barh(labels[::-1], vals[::-1], color=BLUE, height=0.55)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 4, i, f"{v:.0f}", va="center", color=TEXT, fontsize=8)
    ax.set_xlabel("median ms")
    ax.set_title(f"Median per-stage latency ({name})", loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    out = IMG / f"breakdown_{name}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out.name


def fig_sweep(all_r: dict) -> str | None:
    order = [("local", "VLM TTFT ≈ 0"), ("vlm-ttft-150ms", "TTFT 150 ms"),
             ("vlm-ttft-300ms", "TTFT 300 ms"), ("ablation-no-speculation", "no speculation")]
    rows = [(lab, all_r[p]["dialogue"]["summary"]["ttfab_ms"]) for p, lab in order
            if p in all_r and "dialogue" in all_r[p]]
    if len(rows) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    xs = range(len(rows))
    w = 0.36
    ax.bar([x - w / 2 - 0.01 for x in xs], [t["p50"] for _, t in rows], w, color=BLUE, label="p50")
    ax.bar([x + w / 2 + 0.01 for x in xs], [t["p95"] for _, t in rows], w, color=ORANGE, label="p95")
    ax.set_xticks(list(xs), [lab for lab, _ in rows])
    ax.set_ylabel("client TTFAB (ms)")
    _ref(ax, y=500, label="500 ms")
    ax.set_ylim(0, 760)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("TTFAB vs. VLM time-to-first-token, and without speculation", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    out = IMG / "ttfab_sweep.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out.name


def fig_bargein(r: dict, name: str) -> str | None:
    rows = [x["cancel_latency_ms"] for x in r.get("bargein", {}).get("rows", []) if x.get("cancel_latency_ms")]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.hist(rows, bins=range(40, 200, 8), color=AQUA, edgecolor="white", linewidth=2)
    _ref(ax, x=150, label="150 ms target")
    ax.set_xlabel("barge-in: true speech onset → cancel received by client (ms)")
    ax.set_ylabel("trials")
    ax.set_title(f"Barge-in cancellation latency ({name}, n={len(rows)})", loc="left", fontsize=10)
    out = IMG / f"bargein_{name}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out.name


def fig_vision(r: dict) -> str | None:
    v = r.get("vision")
    if not v:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    placed: list[tuple[float, float]] = []
    for m in v["methods"]:
        x, y = m["image_tokens_per_turn"]["mean"], 100 * m["qa_before_acc"]
        ours = m["method"].startswith("keyframe")
        ax.scatter([x], [y], s=60 if ours else 40, color=BLUE if ours else GRAY, zorder=3,
                   edgecolor="white", linewidth=2)
        # stack labels of (near-)coincident points instead of over-printing them
        k = sum(1 for px, py in placed if abs(py - y) < 6 and abs(px / x - 1) < 0.3)
        placed.append((x, y))
        ax.annotate(m["method"], (x, y), textcoords="offset points", xytext=(6, -3 - 11 * k),
                    fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(150, 60000)
    ax.set_ylim(-5, 110)
    ax.set_xlabel("image tokens sent per turn (log scale)")
    ax.set_ylabel("'what was before?' accuracy (%)")
    ax.set_title("Visual context cost vs. temporal recall (grounded VQA)", loc="left", fontsize=10)
    out = IMG / "vision_tradeoff.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out.name


def _p(d: dict | None, k="p50") -> str:
    return "–" if not d or not d.get("n") else f"{d[k]:.0f}"


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    all_r = load()
    md = ["# Benchmark results", "",
          "Generated by `python -m bench.report` from `bench/results/*/results.json`. "
          "Every number below comes from a real run of the code in this repository; see "
          "[REPORT.md](../REPORT.md) (Methodology, Limitations) for how it is measured and what it does not cover.", ""]
    # headline profiles first (offline stack, then real models), experiments and ablations last
    order = sorted(all_r, key=lambda n: (n != "local", not n.startswith("hybrid"),
                                         n.startswith(("ablation", "ab-", "emul", "groq-caption-ahead-v2")), n))
    for name in order:
        r = all_r[name]
        md += [f"## Profile `{name}`", "", f"*{r.get('generated', '')}* · env `{r.get('env', {})}` · "
               f"engines `{r.get('engines', '–')}` · machine `{r.get('machine', {}).get('platform', '')}`, "
               f"{r.get('machine', {}).get('cores', '?')} logical cores", ""]
        if "dialogue" in r:
            s = r["dialogue"]["summary"]
            t = s["ttfab_ms"]
            md += ["### Phase 3 - pipelined TTFAB and visual-verbal accuracy", "",
                   "| turns | TTFAB p50 | p90 | p95 | max | < 500 ms | accuracy | ASR WER | speculative hit |",
                   "|---|---|---|---|---|---|---|---|---|",
                   f"| {s['responded']}/{s['turns']} | {_p(t)} | {_p(t, 'p90')} | {_p(t, 'p95')} | {_p(t, 'max')} | "
                   f"{100 * (s['ttfab_under_500ms'] or 0):.0f}% | {100 * (s['accuracy'] or 0):.1f}% | "
                   f"{100 * (s['asr_wer'] or 0):.1f}% | {100 * (s['speculative_hit_rate'] or 0):.0f}% |", "",
                   "Accuracy by question type: " + ", ".join(
                       f"{k} {100 * v['acc']:.0f}% (n={v['n']})" for k, v in s["accuracy_by_kind"].items()), ""]
            routes = s.get("routes") or {}
            if "text" in routes:   # caption-ahead profile: which turns skipped the VLM
                names = {"text": "fast text model over background descriptions", "vision": "VLM with images (fallback)"}
                md += ["| answered by | turns | TTFAB p50 | max | accuracy |", "|---|---|---|---|---|"]
                md += [f"| {names[k]} | {v['n']} | {_p(v['ttfab_ms'])} | {_p(v['ttfab_ms'], 'max')} | "
                       f"{100 * v['accuracy']:.0f}% |" for k, v in routes.items()] + [""]
            md += ["| server stage (ms) | p50 | p95 |", "|---|---|---|"]
            for k, v in s["server"].items():
                md.append(f"| {k} | {_p(v)} | {_p(v, 'p95')} |")
            md.append("")
            for f in (fig_ttfab(r, name), fig_breakdown(r, name)):
                if f:
                    md += [f"![{f}](img/{f})", ""]
        if "bargein" in r:
            s = r["bargein"]["summary"]
            md += ["### Phase 4 - barge-in", "",
                   "| trials | cancelled | onset→cancel p50 | p95 | max | < 150 ms | VAD detect p50 | server exec p50 | stale frames | follow-up acc | follow-up TTFAB p50 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|",
                   f"| {s['trials']} | {s['cancelled']} | {_p(s['cancel_latency_ms'])} | {_p(s['cancel_latency_ms'], 'p95')} | "
                   f"{_p(s['cancel_latency_ms'], 'max')} | {100 * (s['under_150ms'] or 0):.0f}% | {_p(s['detect_ms'])} | "
                   f"{s['server_exec_ms'].get('p50', '–')} | {s['stale_frames_after_cancel']} | "
                   f"{100 * (s['followup_accuracy'] or 0):.0f}% | {_p(s['followup_ttfab_ms'])} |", ""]
            f = fig_bargein(r, name)
            if f:
                md += [f"![{f}](img/{f})", ""]
        if "false_bargein" in r:
            s = r["false_bargein"]["summary"]
            md += ["False barge-in (loud non-speech bursts at -12 dBFS during playback; half the trials "
                   f"also with residual echo of the agent's voice at -30 dB): **{s['false_cancel_rate'] * 100:.0f}%** "
                   f"of {s['trials']} trials cancelled. " + ", ".join(
                       f"{k}: {v['false_cancels']}/{v['n']}" for k, v in s.items() if isinstance(v, dict)), ""]
        if "vad" in r:
            md += ["### Phase 1 - VAD precision", "",
                   "| condition | VAD | frame P | frame R | F1 | utt. detected | onset p50 ms | endpoint p50 ms | premature ends/utt | false starts/min | µs/frame |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for c in r["vad"]["conditions"]:
                md.append(f"| {c['condition']} | {c['vad']} | {c['frame_precision']:.3f} | {c['frame_recall']:.3f} | "
                          f"{c['frame_f1']:.3f} | {100 * c['utterance_detection']:.0f}% | {_p(c['onset_latency_ms'])} | "
                          f"{_p(c['endpoint_latency_ms'])} | {c['premature_endpoints_per_utt']:.2f} | "
                          f"{'–' if c['false_starts_per_min'] is None else c['false_starts_per_min']} | {c['cpu_us_per_frame']:.0f} |")
            md.append("")
        if "vision" in r:
            v = r["vision"]
            md += ["### Phase 2 - visual frame filtering", "",
                   f"{v['scripts']} synthetic videos × {v['duration_s']:.0f} s at {v['fps']:.0f} fps, with sensor noise, "
                   "±3 px camera jitter, ±5 % flicker and motion-blurred transitions; ~20 % of scenes last < 1 s.", "",
                   "| method | frames kept | kept/min | CPU ms/frame | scene recall | <1 s scene recall | image tokens/turn | QA 'now' | QA 'before' |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for m in v["methods"]:
                cpu = m["cpu_ms_per_frame"]["p50"] if m["cpu_ms_per_frame"] else 0
                md.append(f"| {m['method']} | {m['frames_kept_pct']:.1f}% | {m['kept_per_min']:.0f} | {cpu:.2f} | "
                          f"{100 * m['scene_recall']:.1f}% | {100 * m['short_scene_recall']:.1f}% | "
                          f"{m['image_tokens_per_turn']['mean']:.0f} | {100 * m['qa_current_acc']:.1f}% | {100 * m['qa_before_acc']:.1f}% |")
            md.append("")
            f = fig_vision(r)
            if f:
                md += [f"![{f}](img/{f})", ""]
    f = fig_sweep(all_r)
    if f:
        md += ["## Sensitivity: VLM time-to-first-token and speculation", "", f"![{f}](img/{f})", ""]
    (DOCS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {DOCS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
