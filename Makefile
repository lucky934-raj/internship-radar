# Run `make help` to see the steps in order.
PY ?= .venv/bin/python
MODEL ?= llama3.2:3b
export OLLAMA_MODEL := $(MODEL)

help:
	@echo "make setup   - create .venv and install packages"
	@echo "make db      - start Postgres + pgvector in Docker"
	@echo "make model   - download the local LLM (default llama3.2:3b; MODEL=llama3.1:8b for 16 GB+ Macs)"
	@echo "make seed    - extract + embed + store the 16 seed listings"
	@echo "make run     - start the app at http://localhost:8000"
	@echo "make test    - run unit tests"
	@echo "make eval    - replay recorded LLM outputs through the extractor (no Ollama needed)"

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

db:
	@docker info >/dev/null 2>&1 || (echo "Docker is not running. Open Docker Desktop (open -a Docker), wait for it, then retry." && exit 1)
	docker compose up -d db
	@echo "Waiting for Postgres..."; for i in $$(seq 1 30); do docker compose exec -T db pg_isready -U radar >/dev/null 2>&1 && echo "Postgres is ready" && exit 0; sleep 1; done; echo "Postgres did not start: run docker compose logs db"; exit 1

model:
	ollama pull $(MODEL)

seed:
	$(PY) -m app.ingest data/raw/seed_listings.json

run:
	$(PY) -m uvicorn app.api:app --reload --port 8000

test:
	$(PY) -m pytest -q

eval:
	$(PY) -m eval.eval_extraction eval/fixtures/extraction_gold.jsonl --recorded-only \
		--expect-unrecorded eval/recordings/unrecorded.txt --thresholds
	$(PY) -m eval.eval_matching eval/fixtures/matching_students.jsonl --thresholds

.PHONY: help setup db model seed run test eval
