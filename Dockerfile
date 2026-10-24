# The API image.
#
# The ML extras (torch, transformers) are only needed for the embedding
# models. The serving process embeds queries on the fly, so it does need
# them — but it does NOT need qdrant-client's fastembed extra, since the
# ColBERT path uses the installed fastembed package.
#
# For a GPU deployment, build with:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04 .

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE=1 \
    HF_HOME=/hf-cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8100/health').read()"

CMD ["python", "-m", "uvicorn", "mmsearch.api:app", "--host", "0.0.0.0", "--port", "8100"]
