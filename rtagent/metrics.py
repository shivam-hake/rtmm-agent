"""Process-wide telemetry: JSONL event log + rolling percentiles + Prometheus text."""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


def pct(values, qs=(50, 90, 95, 99)) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "mean": round(float(v.mean()), 1), "min": round(float(v.min()), 1),
           "max": round(float(v.max()), 1)}
    for q in qs:
        out[f"p{q}"] = round(float(np.percentile(v, q)), 1)
    return out


class Telemetry:
    KEYS = ("server_ttfab_ms", "endpoint_wait_ms", "asr_finalize_ms", "llm_ttft_ms", "tts_first_ms",
            "bargein_detect_ms", "bargein_cancel_exec_ms", "image_tokens")

    def __init__(self, runs_dir: str | Path):
        self.dir = Path(runs_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"events-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self._fh = None
        self._lock = threading.Lock()
        self.series: dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))
        self.counters: dict[str, int] = defaultdict(int)

    def record(self, kind: str, data: dict) -> None:
        row = {"kind": kind, "ts": time.time(), **data}
        with self._lock:
            if self._fh is None:
                self._fh = open(self.path, "a", encoding="utf-8")
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()
            self.counters[kind] += 1
            for k in self.KEYS:
                if isinstance(data.get(k), (int, float)):
                    self.series[k].append(float(data[k]))

    def incr(self, key: str, n: int = 1) -> None:
        self.counters[key] += n

    def summary(self) -> dict:
        return {"counters": dict(self.counters),
                "latency": {k: pct(v) for k, v in self.series.items()}}

    def prometheus(self) -> str:
        lines = []
        for k, v in self.counters.items():
            lines.append(f'rta_events_total{{kind="{k}"}} {v}')
        for k, series in self.series.items():
            s = pct(series)
            for q in ("p50", "p90", "p95", "p99"):
                if q in s:
                    lines.append(f'rta_{k}{{quantile="0.{q[1:]}"}} {s[q]}')
            lines.append(f"rta_{k}_count {s.get('n', 0)}")
        return "\n".join(lines) + "\n"
