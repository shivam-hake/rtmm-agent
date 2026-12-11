# One-shot local setup on Windows (PowerShell): venv + deps + models + tests.
# Tip: keep the repo in a short path (e.g. C:\src\rtmm-agent) - some model files
# have long names and Windows' 260-character path limit applies.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv\Scripts\python.exe -m pytest
Write-Host "Ready. Start with:  .\.venv\Scripts\python.exe -m rtagent   then open http://localhost:8000"
