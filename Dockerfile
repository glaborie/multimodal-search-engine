# The API image.
#
# Dependencies are installed from uv.lock, so the image is reproducible: the
# same pinned versions as `make venv`, not whatever the open-ended ranges in
# pyproject.toml resolve to on build day.
#
# torch resolves from the CPU wheel index (see [tool.uv.sources] in
# pyproject.toml). The default PyPI wheel is the CUDA build and pulls in
# ~4 GB of nvidia/* wheels that a CPU deployment can never load.
#
#   CPU (default):  docker build -t mmsearch-api .
#   CUDA:           docker build --build-arg TORCH_FLAVOR=cuda -t mmsearch-api .
#
# The CUDA build needs no CUDA base image: the wheels bundle the runtime, so
# only the host driver is required (run with `--gpus all`). The serving
# process embeds queries on the fly, so it does need torch and transformers -
# but not qdrant-client's fastembed extra, since the ColBERT path uses the
# installed fastembed package.

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/hf-cache \
    UV_PROJECT_ENVIRONMENT=/usr/local \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Pin the uv release: the lockfile format is tied to it.
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so the layer is cached across code changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --python /usr/local/bin/python

# The CUDA build replaces the locked CPU wheel. The version stays pinned, so
# this is the only difference between the two flavours.
ARG TORCH_FLAVOR=cpu
RUN if [ "$TORCH_FLAVOR" = "cuda" ]; then \
        uv pip install --python /usr/local/bin/python --index pytorch-cu130 \
            "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"; \
    fi

# `--no-deps` keeps this step from re-resolving: the dependencies are already
# installed from the lock, and re-running `uv sync` here would revert the
# TORCH_FLAVOR swap above.
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --python /usr/local/bin/python --no-deps -e .

EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8100/health').read()"

CMD ["python", "-m", "uvicorn", "mmsearch.api:app", "--host", "0.0.0.0", "--port", "8100"]
