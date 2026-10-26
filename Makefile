# Multimodal Search Engine — task runner.
#
# Everything runs inside WSL (Ubuntu), where the project lives.
#   wsl.exe -d Ubuntu -- bash -lc 'cd /home/glaborie/multimodal-search-engine && make help'
#
# Run `make help` for the target list.

SHELL := /bin/bash
.DEFAULT_GOAL := help

# `uv` lives in the user's bin dir, which a non-login shell does not source.
export PATH := $(HOME)/.local/bin:$(PATH)

PY := .venv/bin/python
UV := uv
COMPOSE := docker compose

# Pinned torch builds for `venv-gpu`. Keep these in step with the versions in
# uv.lock (the CPU wheels) and with TORCH_FLAVOR in the Dockerfile.
TORCH_VERSION   ?= 2.14.1
TORCHVISION_VERSION ?= 0.29.1
CUDA_INDEX      ?= pytorch-cu130

# --- configuration (override on the command line) ----------------------
DATASET       ?= jxie/flickr8k
SPLIT         ?= test
LIMIT         ?= 1000
CAPTIONS      ?= 5
QUERY         ?= two brown dogs playing in the snow
STRATEGY      ?= hybrid
STRATEGIES    ?= dense hybrid
FUSION        ?= rrf
# Host 8100 is already bound by the unrelated `api-api-1` stack on this
# machine, and 6340 by this project's own Qdrant. 8110 is free.
PORT          ?= 8110
HOST          ?= 0.0.0.0

.PHONY: help
help: ## Show this help
	@echo "Multimodal Search Engine"
	@echo ""
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Common overrides: LIMIT=500 CAPTIONS=5 QUERY=\"...\" STRATEGY=dense DATASET_NAME=flickr8k-golden-holdout"

# --- environment --------------------------------------------------------
# The venv is a real isolated environment built from uv.lock: nothing is
# borrowed from ~/.local, so a stale system MLflow or a broken openai/distro
# pair cannot leak into the test run or the API.
.PHONY: venv
venv: ## Create the isolated venv from uv.lock (CPU torch)
	@if grep -qs 'include-system-site-packages = true' .venv/pyvenv.cfg; then \
		echo "recreating .venv: it was built with --system-site-packages and is not isolated"; \
		rm -rf .venv; \
	fi
	$(UV) sync --locked --extra dev --python 3.10
	@$(PY) -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

.PHONY: venv-gpu
venv-gpu: venv ## Rebuild the venv with the CUDA torch build
	$(UV) pip install --python $(PY) --index $(CUDA_INDEX) \
		"torch==$(TORCH_VERSION)+cu130" "torchvision==$(TORCHVISION_VERSION)+cu130"
	@$(PY) -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

.PHONY: install
install: venv ## Install runtime dependencies (alias for venv)

.PHONY: lock
lock: ## Re-resolve and rewrite uv.lock
	$(UV) lock

.PHONY: lock-check
lock-check: ## Fail if uv.lock is out of date with pyproject.toml
	$(UV) lock --check

# --- stack --------------------------------------------------------------
.PHONY: up
up: ## Start Qdrant (docker compose)
	$(COMPOSE) up -d qdrant
	@echo "waiting for qdrant..."
	@until curl -sf http://localhost:6340/readyz >/dev/null 2>&1; do sleep 1; done
	@curl -s http://localhost:6340/readyz && echo

.PHONY: down
down: ## Stop the stack and remove volumes
	$(COMPOSE) down -v

.PHONY: logs
logs: ## Tail Qdrant logs
	$(COMPOSE) logs -f qdrant

.PHONY: ps
ps: ## Show running containers
	docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'

# --- indexing -----------------------------------------------------------
.PHONY: setup
setup: ## Create the Qdrant collections and indexes
	$(PY) -m mmsearch.cli setup

.PHONY: ingest
ingest: ## Embed and index the dataset (LIMIT=1000)
	$(PY) -m mmsearch.cli index --limit $(LIMIT)

.PHONY: ingest-skip
ingest-skip: ## Ingest new assets only, skipping existing points (LIMIT=1000)
	$(PY) -m mmsearch.cli index --limit $(LIMIT) --skip-existing

.PHONY: ingest-prune
ingest-prune: ## Ingest new assets, then delete stale points not refreshed (LIMIT=1000)
	$(PY) -m mmsearch.cli index --limit $(LIMIT) --skip-existing --prune

.PHONY: reindex
reindex: setup ingest ## Recreate collections and re-index from scratch

.PHONY: reset
reset: ## Delete both collections
	-curl -s -X DELETE http://localhost:6340/collections/mm_assets >/dev/null
	-curl -s -X DELETE http://localhost:6340/collections/mm_rerank >/dev/null
	@echo "collections deleted"

# --- querying -----------------------------------------------------------
.PHONY: search
search: ## Query the index (QUERY="..." STRATEGY=hybrid)
	$(PY) -m mmsearch.cli search "$(QUERY)" --strategy $(STRATEGY) --fusion $(FUSION) --limit 10

.PHONY: eval
eval: ## Measure retrieval quality (LIMIT=300 CAPTIONS=5)
	$(PY) -m mmsearch.cli eval --limit $(LIMIT) --captions $(CAPTIONS) \
		--strategies $(STRATEGIES) --check-ann

.PHONY: tune
tune: ## Sweep fusion weights on the tune half of the golden set
	@echo "sweeping RRF weights (lexical, dense) on the 'tune' split..."
	@for w in "0.1 0.9" "0.2 0.8" "0.3 0.7" "0.4 0.6" "0.5 0.5" "0.7 0.3" "0.9 0.1"; do \
		printf "weights %-9s " "$$w"; \
		$(PY) -m mmsearch.cli eval --limit $(LIMIT) --captions $(CAPTIONS) \
			--split tune --strategies hybrid --fusion rrf_weighted --weights $$w 2>/dev/null \
			| grep -E "^hybrid" ; \
	done

.PHONY: validate
validate: ## Validate the tuned weights on the held-out half
	$(PY) -m mmsearch.cli eval --limit $(LIMIT) --captions $(CAPTIONS) \
		--split holdout --strategies dense hybrid --check-ann

.PHONY: describe
describe: ## Show the collection schemas
	$(PY) -m mmsearch.cli describe

.PHONY: similar
similar: ## Image-to-image search from a seeded asset (ASSET_ID=...)
	@test -n "$(ASSET_ID)" || (echo "usage: make similar ASSET_ID=<asset_id>"; exit 1)
	$(PY) -m mmsearch.cli search --strategy similar --asset-id "$(ASSET_ID)" --limit 10

.PHONY: rerank
rerank: ## Two-stage late-interaction search (QUERY="...")
	$(PY) -m mmsearch.cli search "$(QUERY)" --strategy rerank --limit 10

# --- datasets (MLflow-managed golden sets) -----------------------------
# `dataset-sync` materialises the held-out golden sets once; every target
# below then experiments against the stored records, without touching the
# corpus (no HF download, no image decode).
DATASET_NAME  ?= flickr8k-golden-holdout
GOLDEN_TUNE   ?= flickr8k-golden-tune

# A bare `mlflow` command uses MLflow's default local store (sqlite:///mlflow.db
# in the current directory), not the server on :5001. That file exists here, so
# `mlflow datasets list --experiment-id 1` prints an empty table instead of the
# two golden sets. Exporting the URI makes every mlflow command run through
# this Makefile talk to the same server the app and the tracking code use.
MLFLOW_URI            ?= http://localhost:5001
MLFLOW_EXPERIMENT_ID  ?= 1
export MLFLOW_TRACKING_URI := $(MLFLOW_URI)

.PHONY: mlflow-datasets
mlflow-datasets: ## List datasets via the MLflow CLI (not the default local store)
	$(PY) -m mlflow datasets list --experiment-id $(MLFLOW_EXPERIMENT_ID)

.PHONY: datasets
datasets: ## List stored MLflow golden datasets
	$(PY) -m mmsearch.cli dataset list

.PHONY: dataset-show
dataset-show: ## Print records from a dataset (DATASET_NAME=... LIMIT=10)
	$(PY) -m mmsearch.cli dataset show $(DATASET_NAME) --limit $(LIMIT)

.PHONY: dataset-sync
dataset-sync: ## Build the tune/holdout golden datasets from the corpus
	$(PY) -m mmsearch.cli dataset sync --limit $(LIMIT) --captions $(CAPTIONS)

.PHONY: eval-dataset
eval-dataset: ## Experiment against one stored dataset (DATASET_NAME=...)
	$(PY) -m mmsearch.cli eval --dataset-name $(DATASET_NAME) \
		--strategies $(STRATEGIES) --check-ann

.PHONY: tune-dataset
tune-dataset: ## Sweep RRF weights against the stored tune dataset
	@echo "sweeping RRF weights (lexical, dense) against $(GOLDEN_TUNE)..."
	@for w in "0.1 0.9" "0.2 0.8" "0.3 0.7" "0.4 0.6" "0.5 0.5" "0.7 0.3" "0.9 0.1"; do \
		printf "weights %-9s " "$$w"; \
		$(PY) -m mmsearch.cli eval --dataset-name $(GOLDEN_TUNE) \
			--strategies hybrid --fusion rrf_weighted --weights $$w 2>/dev/null \
			| grep -E "^hybrid" ; \
	done

.PHONY: experiment
experiment: ## Run the dataset-based experiment: tune sweep + holdout check
	@$(MAKE) --no-print-directory tune-dataset
	@$(MAKE) --no-print-directory eval-dataset DATASET_NAME=$(DATASET_NAME)
	@echo ""
	@echo "datasets: http://localhost:5001/#/experiments/1/datasets"
	@$(MAKE) --no-print-directory datasets

# --- API ----------------------------------------------------------------
.PHONY: api
api: ## Start the API in the foreground (PORT=8110)
	@$(MAKE) --no-print-directory check-port
	$(PY) -m uvicorn mmsearch.api:app --host $(HOST) --port $(PORT)

.PHONY: api-bg
api-bg: ## Start the API in the background
	@$(MAKE) --no-print-directory check-port
	@nohup $(PY) -m uvicorn mmsearch.api:app --host $(HOST) --port $(PORT) \
		> /tmp/mmsearch-api.log 2>&1 & echo $$! > /tmp/mmsearch-api.pid
	@echo "API starting on $(HOST):$(PORT) (pid $$(cat /tmp/mmsearch-api.pid))"
	@echo "logs: /tmp/mmsearch-api.log"

.PHONY: check-port
check-port: ## Fail fast if the API port is already bound
	@if ss -ltn 2>/dev/null | grep -qE ":$(PORT)[[:space:]]"; then \
		echo "ERROR: host port $(PORT) is already in use."; \
		echo "       find the owner with: docker ps --format '{{.Names}} {{.Ports}}' | grep :$(PORT)"; \
		echo "       then re-run with a different port: make api PORT=8210"; \
		exit 1; \
	else echo "port $(PORT) is free"; fi

.PHONY: api-stop
api-stop: ## Stop the background API
	-@if [ -f /tmp/mmsearch-api.pid ]; then \
		kill $$(cat /tmp/mmsearch-api.pid) 2>/dev/null && echo "stopped"; \
		rm -f /tmp/mmsearch-api.pid; \
	else echo "not running"; fi

.PHONY: api-health
api-health: ## Check the API health endpoint
	@curl -s --max-time 20 http://localhost:$(PORT)/health || echo "API not responding"

.PHONY: api-smoke
api-smoke: ## Smoke-test every API endpoint
	@echo "--- /health ---";        curl -s --max-time 30 http://localhost:$(PORT)/health
	@echo ""; echo "--- /schema ---"; curl -s --max-time 30 http://localhost:$(PORT)/schema
	@echo ""; echo "--- /search/text (hybrid) ---"
	@curl -s --max-time 90 -X POST http://localhost:$(PORT)/search/text \
		-H 'Content-Type: application/json' \
		-d '{"query":"$(QUERY)","strategy":"hybrid","limit":3}'
	@echo ""; echo "--- /search/similar (image-to-image) ---"
	@ASSET=$$(curl -s --max-time 90 -X POST http://localhost:$(PORT)/search/text \
		-H 'Content-Type: application/json' \
		-d '{"query":"$(QUERY)","strategy":"dense","limit":1}' \
		| python -c "import sys,json; print(json.load(sys.stdin)['hits'][0]['asset_id'])"); \
	curl -s --max-time 90 -X POST http://localhost:$(PORT)/search/similar \
		-H 'Content-Type: application/json' \
		-d "{\"asset_id\":\"$$ASSET\",\"limit\":3}"
	@echo ""

# --- tests --------------------------------------------------------------
.PHONY: test
test: ## Run unit tests (no external services needed)
	$(PY) -m pytest tests -q -p no:cacheprovider -m "not integration"

.PHONY: test-integration
test-integration: ## Run integration tests against a live Qdrant
	MM_RUN_INTEGRATION=1 $(PY) -m pytest tests/test_qdrant_integration.py -q -p no:cacheprovider

.PHONY: test-all
test-all: test test-integration ## Run every test

.PHONY: lint
lint: ## Lint the source tree
	$(PY) -m ruff check src/ tests/

.PHONY: fmt
fmt: ## Auto-fix lint issues and normalise formatting
	$(PY) -m ruff check --fix src/ tests/
	$(PY) -m ruff format src/ tests/

# --- housekeeping -------------------------------------------------------
.PHONY: clean
clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache **/__pycache__ src/*.egg-info
	find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

.PHONY: smoke
smoke: ## Full end-to-end check against a running stack
	@$(MAKE) --no-print-directory api-health
	@$(MAKE) --no-print-directory describe
	@$(MAKE) --no-print-directory search
