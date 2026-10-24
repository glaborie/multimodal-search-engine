"""FastAPI service exposing the multimodal search engine.

Endpoints mirror the strategies:

    POST /search/text      text query  (dense | hybrid | rerank | diverse)
    POST /search/image     image query (same strategies, cross-modal)
    POST /search/similar   image-to-image from an existing asset
    GET  /assets/{id}/similar
    GET  /schema            collection layout
    GET  /health
"""

from __future__ import annotations

import base64
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mmsearch.config import get_settings
from mmsearch.schema import describe, ensure_dense_collection, ensure_rerank_collection, make_client
from mmsearch.strategies import SearchEngine, SearchRequest

log = logging.getLogger(__name__)
settings = get_settings()

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = make_client(settings.qdrant_url, settings.qdrant_api_key, settings.qdrant_prefer_grpc)
    ensure_dense_collection(
        client,
        settings.dense_collection,
        siglip_dim=settings.siglip_dim,
        siglip_text_dim=settings.siglip_dim,
        datatype=settings.dense_datatype,
    )
    ensure_rerank_collection(
        client,
        settings.rerank_collection,
        colbert_dim=settings.colbert_dim,
        datatype=settings.dense_datatype,
    )

    from mmsearch.embeddings import SiglipEncoder

    encoder = SiglipEncoder(
        settings.siglip_model, settings.device, settings.dtype, settings.siglip_batch_size
    )
    _state["client"] = client
    _state["engine"] = SearchEngine(
        client,
        dense_collection=settings.dense_collection,
        rerank_collection=settings.rerank_collection,
        encoder=encoder,
        default_weights=settings.rrf_weights,
        rrf_k=settings.rrf_k,
    )
    yield
    client.close()


app = FastAPI(title="Multimodal Search Engine", version="0.1.0", lifespan=lifespan)


class SearchBody(BaseModel):
    query: str = Field(..., description="Text query")
    strategy: str = Field("hybrid", description="dense | hybrid | rerank | diverse")
    limit: int = 10
    fusion: str = "rrf"
    using: str = "siglip"
    tags: list[str] | None = None
    source: str | None = None
    candidate_limit: int = 100


class ImageSearchBody(BaseModel):
    image_base64: str = Field(..., description="base64-encoded image bytes")
    strategy: str = "hybrid"
    limit: int = 10
    fusion: str = "rrf"
    using: str = "siglip"


class HitModel(BaseModel):
    id: int | str
    score: float
    asset_id: str | None = None
    caption: str | None = None
    payload: dict = {}


class SearchResponseModel(BaseModel):
    strategy: str
    latency_ms: float
    candidates_considered: int = 0
    notes: list[str] = []
    hits: list[HitModel]


@app.get("/health")
def health() -> dict:
    client = _state.get("client")
    if client is None:
        return {"status": "starting"}
    try:
        return {"status": "ok", "qdrant": client.info().version}
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/schema")
def schema() -> list[dict]:
    client = _state["client"]
    out = []
    for name in (settings.dense_collection, settings.rerank_collection):
        if client.collection_exists(name):
            out.append(describe(client, name))
    return out


@app.post("/search/text", response_model=SearchResponseModel)
def search_text(body: SearchBody) -> SearchResponseModel:
    engine = _state["engine"]
    req = SearchRequest(
        text=body.query,
        strategy=body.strategy,  # type: ignore[arg-type]
        limit=body.limit,
        fusion=body.fusion,  # type: ignore[arg-type]
        using=body.using,
        candidate_limit=body.candidate_limit,
        tags=body.tags,
        source=body.source,
    )
    resp = engine.search(req)
    return SearchResponseModel(
        strategy=resp.strategy,
        latency_ms=resp.latency_ms,
        candidates_considered=resp.candidates_considered,
        notes=resp.notes,
        hits=[
            HitModel(
                id=h.id, score=h.score, asset_id=h.asset_id, caption=h.caption, payload=h.payload
            )
            for h in resp.hits
        ],
    )


@app.post("/search/image", response_model=SearchResponseModel)
def search_image(body: ImageSearchBody) -> SearchResponseModel:
    from PIL import Image

    engine = _state["engine"]
    try:
        raw = base64.b64decode(body.image_base64)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"bad image: {exc}") from exc

    req = SearchRequest(
        image=image,
        strategy=body.strategy,  # type: ignore[arg-type]
        limit=body.limit,
        fusion=body.fusion,  # type: ignore[arg-type]
        using=body.using,
    )
    resp = engine.search(req)
    return SearchResponseModel(
        strategy=resp.strategy,
        latency_ms=resp.latency_ms,
        candidates_considered=resp.candidates_considered,
        notes=resp.notes,
        hits=[
            HitModel(
                id=h.id, score=h.score, asset_id=h.asset_id, caption=h.caption, payload=h.payload
            )
            for h in resp.hits
        ],
    )


@app.get("/assets/similar", response_model=SearchResponseModel)
def similar(asset_id: str, limit: int = 10) -> SearchResponseModel:
    """Image-to-image search seeded from an indexed asset.

    ``asset_id`` is a query parameter, not a path parameter, because asset
    ids contain ``/`` (the dataset and shard names are paths). A path
    parameter cannot hold a slash, and percent-encoding it does not help:
    the ASGI server decodes ``%2F`` before routing, so the route still
    fails to match.
    """
    engine = _state["engine"]
    req = SearchRequest(asset_id=asset_id, strategy="similar", limit=limit)
    try:
        resp = engine.search(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SearchResponseModel(
        strategy=resp.strategy,
        latency_ms=resp.latency_ms,
        candidates_considered=resp.candidates_considered,
        notes=resp.notes,
        hits=[
            HitModel(
                id=h.id, score=h.score, asset_id=h.asset_id, caption=h.caption, payload=h.payload
            )
            for h in resp.hits
        ],
    )


class SimilarBody(BaseModel):
    asset_id: str = Field(..., description="seed asset for image-to-image search")
    limit: int = 10


@app.post("/search/similar", response_model=SearchResponseModel)
def search_similar(body: SimilarBody) -> SearchResponseModel:
    """Image-to-image search, POST form.

    Preferred over the GET query-parameter form for scripting: the asset id
    stays out of the URL entirely, so no escaping is ever needed.
    """
    engine = _state["engine"]
    req = SearchRequest(asset_id=body.asset_id, strategy="similar", limit=body.limit)
    try:
        resp = engine.search(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SearchResponseModel(
        strategy=resp.strategy,
        latency_ms=resp.latency_ms,
        candidates_considered=resp.candidates_considered,
        notes=resp.notes,
        hits=[
            HitModel(
                id=h.id, score=h.score, asset_id=h.asset_id, caption=h.caption, payload=h.payload
            )
            for h in resp.hits
        ],
    )
