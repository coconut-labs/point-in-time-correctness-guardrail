VENV := .venv
PY   := $(VENV)/bin/python
PIP  := $(VENV)/bin/pip

.PHONY: setup test run clean

setup:              ## venv + pinned deps
	python3 -m venv $(VENV)
	$(PIP) install -q -U pip
	$(PIP) install -q -r requirements.txt

test:               ## the leakage + guardrail tests (deterministic, no network)
	$(PY) -m pytest -q

run:                ## build leaky vs point-in-time tables, score guardrail/schema/AUC -> results/pit.json
	$(PY) scripts/run.py

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ results/pit.json
