#!/usr/bin/env bash
# One-shot local setup: venv + deps + models + tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
python scripts/download_models.py
python -m pytest
echo "Ready. Start with:  . .venv/bin/activate && python -m rtagent   then open http://localhost:8000"
