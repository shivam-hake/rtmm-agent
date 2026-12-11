#!/usr/bin/env bash
# Full benchmark matrix (~35 min on a laptop CPU). Profiles run sequentially so they
# never compete for CPU. Results: bench/results/<profile>/results.json, then RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
# 1) main profile: every suite, local CPU stack, offline grounded VLM (TTFT ~0)
$PY -m bench.run --profile local --turns 40 --trials 20 --false-trials 6
# 2) sensitivity: emulate a hosted VLM's time-to-first-token
$PY -m bench.run --profile vlm-ttft-150ms --suites dialogue --turns 20 --env RTA_GROUNDED_TTFT_MS=150
$PY -m bench.run --profile vlm-ttft-300ms --suites dialogue --turns 20 --env RTA_GROUNDED_TTFT_MS=300
# 3) ablation: no speculative start at the provisional pause
$PY -m bench.run --profile ablation-no-speculation --suites dialogue --turns 20 --env RTA_SPECULATIVE=0
# 4) ablation: energy VAD instead of Silero (barge-in + false barge-in)
$PY -m bench.run --profile ablation-energy-vad --suites bargein,false_bargein --trials 15 --false-trials 6 --env RTA_VAD_BACKEND=energy
$PY -m bench.report
