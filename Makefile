# Healthcare RAG vs. LLM — common tasks.
# `make help` lists everything; `make env` shows which interpreter will be used.

.PHONY: help env install install-dev install-all test lint format check corpus verify-corpus \
        reproduce reproduce-check clean docker-build docker-run

# --------------------------------------------------------------------------- #
# Interpreter resolution
# --------------------------------------------------------------------------- #
# `make reproduce` and `python scripts/reproduce.py` must run the same code in the
# same environment. Previously make hardcoded .venv/bin/python, so the two entry
# points could silently use different interpreters (and therefore different
# installed dependencies) on a machine using conda, pyenv or a system install.
#
# Resolution order, evaluated when make runs:
#   1. $$VIRTUAL_ENV/bin/python  — an activated virtualenv wins, so make matches
#                                  whatever `python scripts/reproduce.py` would use
#   2. ./.venv/bin/python        — the project venv, when it exists and none is active
#   3. python3 on PATH           — no venv anywhere; make does not create one implicitly
#
# Override explicitly with:  make reproduce PY=/path/to/python
PYTHON ?= python3
VENV   ?= .venv
BIN     = $(VENV)/bin

PY ?= $(shell \
  if [ -n "$$VIRTUAL_ENV" ] && [ -x "$$VIRTUAL_ENV/bin/python" ]; then echo "$$VIRTUAL_ENV/bin/python"; \
  elif [ -x "$(VENV)/bin/python" ]; then echo "$(VENV)/bin/python"; \
  else command -v $(PYTHON) || echo $(PYTHON); fi)

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

env:  ## Show the interpreter make will use, and why
	@echo "interpreter : $(PY)"
	@echo "version     : $$($(PY) --version 2>&1)"
	@if [ -n "$$VIRTUAL_ENV" ]; then echo "source      : activated virtualenv ($$VIRTUAL_ENV)"; \
	 elif [ -x "$(VENV)/bin/python" ]; then echo "source      : project venv ($(VENV))"; \
	 else echo "source      : PATH (no virtualenv detected)"; fi
	@echo ""
	@echo "'make reproduce' and 'python scripts/reproduce.py' use this same interpreter"
	@echo "when a virtualenv is active. Override with: make <target> PY=/path/to/python"

$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip

install: $(VENV)  ## Install base + retrieval dependencies into $(VENV)
	$(BIN)/pip install -e '.[core]'

install-dev: $(VENV)  ## Install base + dev (test/lint) dependencies
	$(BIN)/pip install -e '.[dev]'

install-all: $(VENV)  ## Install everything except the heavy local-inference stack
	$(BIN)/pip install -e '.[core,app,benchmarks,dev,notebooks]'

test: ## Run the test suite (no API keys or network required)
	$(PY) -m pytest tests/ -v

lint: ## Lint
	$(PY) -m ruff check .

format: ## Auto-format
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

check: lint test ## Lint then test

corpus: ## Fetch the small reproducible PMC open-access corpus
	$(PY) scripts/fetch_corpus.py --sample

verify-corpus: ## Re-verify corpus checksums against its manifest
	$(PY) scripts/fetch_corpus.py --verify

# NOTE ON EXIT CODES: make maps any failed recipe to exit 2, so `make reproduce-check`
# exits 2 where `python scripts/reproduce.py --check` exits 1. The diagnostics printed are
# identical; scripts that branch on the exit code should call the Python entry point
# directly rather than going through make.
reproduce-check: ## Validate the environment without running the experiment
	$(PY) scripts/reproduce.py --check

reproduce: ## Full reproduction run (requires a reachable LLM backend)
	$(PY) scripts/reproduce.py

clean: ## Remove caches and build artifacts (never touches results/runs/)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist

docker-build: ## Build the Docker image
	docker build -t healthcare-rag-research:2.0.0 .

docker-run: ## Open a shell in the image with results/ and data/ mounted
	docker run --rm -it \
		-v "$(PWD)/results:/app/results" \
		-v "$(PWD)/data:/app/data" \
		-e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
		healthcare-rag-research:2.0.0 bash

.PHONY: coverage integrity validate smoke-test report

coverage: ## Run the offline test suite and report coverage
	$(PY) scripts/test_offline.py --cov --cov-report=term-missing

integrity: ## Run the research-integrity guard checks
	$(PY) scripts/check_integrity.py

validate: ## Validate dataset and configuration offline
	$(PY) scripts/reproduce.py --check

smoke-test: ## Exercise real FAISS and mocked generation with synthetic test fixtures
	$(PY) scripts/test_offline.py tests/test_research_upgrade.py -k 'cli_offline or index_storage' -v

report: ## Regenerate a saved run report with RUN_ID=...
	$(PY) scripts/reproduce.py --report "$(RUN_ID)"

.PHONY: typecheck

typecheck: ## Type-check the protocol and artifact modules (requires mypy)
	$(PY) -m mypy --follow-imports=skip --ignore-missing-imports --check-untyped-defs 		research.py run_artifacts.py annotations.py judge_evaluation.py native_output.py
