IMAGE ?= voice-audit:1.0
PY    ?= python
export PYTHONPATH := src

.PHONY: run build ui sample test test-docker demo bench tune data cfpb lock clean

## One command: build the image and run the end-to-end sample evaluation.
run: build
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE)

## Web UI on http://localhost:8501  (uses keys from .env if present; otherwise offline / paste a key in the sidebar)
ui: build
	docker run --rm -p 8501:8501 $(if $(wildcard .env),--env-file .env,) $(IMAGE) 	  streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false

## Examiner-style custom input (10 hand-written calls, unseen wording)
sample: build
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE) python -m voice_audit.cli run --input data/sample_calls.jsonl --out /app/outputs

build:
	docker build -t $(IMAGE) .

## Full automated test suite inside the container.
test-docker: build
	docker run --rm $(IMAGE) python -m pytest -q

## Local (non-Docker) equivalents
test:
	$(PY) -m pytest -q

demo:
	$(PY) -m voice_audit.cli demo --out outputs

bench:
	$(PY) -m voice_audit.cli bench --out outputs

tune:
	$(PY) -m voice_audit.cli tune --out outputs

## One-time data preparation (already committed to the repo)
data:
	$(PY) scripts/fetch_public_data.py

cfpb:            ## needs GROQ_API_KEY
	$(PY) scripts/cfpb_to_calls.py

lock:
	$(PY) scripts/make_lock.py

clean:
	rm -rf outputs .pytest_cache .hypothesis
