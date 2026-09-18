# syntax=docker/dockerfile:1
#
# Reproducible environment for the RAG vs. LLM healthcare evaluation.
#
# The image deliberately installs [core,app,dev] and NOT [local]. The default backend is
# Ollama, which runs as a separate service, so bundling torch + transformers would add
# roughly 2.5 GB that most users never execute. Build with --build-arg EXTRAS to change
# this (see docs/REPRODUCIBILITY.md).
#
# Build:
#   docker build -t healthcare-rag-research:1.0.0 .
#
# Run the test suite (needs no network and no credentials):
#   docker run --rm healthcare-rag-research:1.0.0 pytest tests/ -v
#
# Validate the environment against a host-side Ollama:
#   docker run --rm -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
#       healthcare-rag-research:1.0.0 python scripts/reproduce.py --check
#
# Full run, persisting results to the host:
#   docker run --rm -v "$PWD/results:/app/results" -v "$PWD/data:/app/data" \
#       -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
#       healthcare-rag-research:1.0.0 python scripts/reproduce.py
#
# Streamlit app:
#   docker run --rm -p 8501:8501 healthcare-rag-research:1.0.0 \
#       streamlit run app.py --server.address=0.0.0.0

FROM python:3.11-slim-bookworm

ARG EXTRAS=core,app,dev

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Cache HuggingFace embedding weights inside the image layer cache.
    HF_HOME=/opt/hf-cache \
    LLM_BACKEND=ollama \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

# git is needed so run manifests can record the commit SHA; build-essential is
# required by some wheels on arm64.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency metadata first, so the dependency layer caches across source edits.
COPY pyproject.toml README.md LICENSE ./
RUN python -m pip install --upgrade pip \
    && pip install -e ".[${EXTRAS}]" || \
       (echo "Dependency installation failed" >&2 && exit 1)

COPY . .

# Reinstall so the flat modules resolve against the copied source.
RUN pip install --no-deps -e .

# Fail the build if the suite does not pass: a broken image never ships.
RUN pytest tests/ -q

# Non-root by default.
RUN useradd --create-home --uid 1000 researcher \
    && mkdir -p /app/results /app/data /app/logs /app/vectorstore /opt/hf-cache \
    && chown -R researcher:researcher /app /opt/hf-cache
USER researcher

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import evaluation, stats_analysis, harness" || exit 1

CMD ["python", "scripts/reproduce.py", "--check"]
