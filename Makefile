PY ?= python
.PHONY: setup models run test bench report demo docker
setup:      ; $(PY) -m pip install -r requirements.txt && $(PY) scripts/download_models.py
models:     ; $(PY) scripts/download_models.py
run:        ; $(PY) -m rtagent
test:       ; $(PY) -m pytest
bench:      ; PYTHON=$(PY) bash scripts/run_benchmarks.sh
report:     ; $(PY) -m bench.report
demo:       ; $(PY) scripts/record_demo.py
docker:     ; docker compose up --build
