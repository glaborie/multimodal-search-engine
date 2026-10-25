"""FastAPI service exposing the multimodal search engine.

Endpoints mirror the strategies:

    POST /search/text      text query  (dense | hybrid | rerank | diverse)
    POST /search/image     image query (same strategies, cross-modal)
    POST /search/similar   image-to-image from an existing asset
    GET  /assets/{id}/similar
    GET  /assets/{id}/image  the source image behind a search hit
    GET  /ui                HTML search UI: results as an image grid
    GET  /schema            collection layout
    GET  /health
"""

from __future__ import annotations

import base64
import html
import io
import logging
from contextlib import asynccontextmanager
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from mmsearch import mlflow_tracking
from mmsearch.config import get_settings
from mmsearch.ingest import load_asset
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

    # Configure tracking at startup rather than at import: a slow or
    # unreachable tracking server then delays startup by at most the probe
    # timeout, instead of hanging a request that arrives later.
    if settings.mlflow_enabled:
        mlflow_tracking.configure(
            tracking_uri=settings.mlflow_tracking_uri,
            experiment=settings.mlflow_experiment,
            enabled=True,
        )
        log.info("mlflow tracking: %s", mlflow_tracking.status())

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


# --------------------------------------------------------------------------
# HTML grid
# --------------------------------------------------------------------------

_UI_STRATEGIES = ("dense", "hybrid", "rerank", "diverse")

_UI_CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  margin: 0; background: #0f1115; color: #e7e9ee;
  font: 15px/1.45 system-ui, -apple-system, sans-serif;
}
main { max-width: 1440px; margin: 0 auto; padding: 24px; }
h1 { font-size: 19px; font-weight: 600; margin: 0 0 16px; }
form { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }
input, select, button {
  font: inherit; padding: 8px 10px; border-radius: 8px;
  border: 1px solid #333a45; background: #171b22; color: inherit;
}
input[name=q] { flex: 1 1 320px; }
button { background: #3b6cf6; border-color: #3b6cf6; color: #fff; cursor: pointer; }
.meta { color: #9aa3b2; font-size: 13px; margin: 0 0 14px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 14px; }
.card {
  margin: 0; display: flex; flex-direction: column; overflow: hidden;
  background: #171b22; border: 1px solid #232833; border-radius: 10px;
}
.card img {
  display: block; width: 100%; aspect-ratio: 4 / 3;
  object-fit: cover; background: #0b0d11;
}
figcaption { padding: 8px 10px 10px; font-size: 13px; display: grid; gap: 4px; }
.score { color: #7dd3a0; font-size: 12px; font-variant-numeric: tabular-nums; }
.caption { color: #cfd4de; }
code { color: #6b7280; font-size: 10px; overflow-wrap: anywhere; }
.empty { color: #9aa3b2; padding: 40px 0; }
"""


def _ui_page(body: str) -> str:
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>multimodal search</title>"
        f"<style>{_UI_CSS}</style></head><body><main>{body}</main></body></html>"
    )


def _ui_form(q: str, strategy: str, limit: int) -> str:
    options = "".join(
        f"<option value='{s}'{' selected' if s == strategy else ''}>{s}</option>"
        for s in _UI_STRATEGIES
    )
    return (
        "<h1>multimodal search</h1>"
        "<form action='/ui' method='get'>"
        f"<input name='q' value='{html.escape(q)}'"
        " placeholder='two brown dogs playing in the snow' autofocus>"
        f"<select name='strategy'>{options}</select>"
        f"<input name='limit' type='number' min='1' max='100' value='{limit}'>"
        "<button type='submit'>search</button>"
        "</form>"
    )


@app.get("/ui", response_class=HTMLResponse)
def ui(q: str = "", strategy: str = "hybrid", limit: int = 24) -> HTMLResponse:
    """Search from the browser; results render as a grid of the source images."""
    strategy = strategy if strategy in _UI_STRATEGIES else "hybrid"
    limit = max(1, min(limit, 100))
    page = _ui_form(q, strategy, limit)

    if not q.strip():
        return HTMLResponse(_ui_page(page))

    engine = _state["engine"]
    req = SearchRequest(text=q, strategy=strategy, limit=limit)
    try:
        resp = engine.search(req)
    except ValueError as exc:
        return HTMLResponse(
            _ui_page(page + f"<p class='empty'>{html.escape(str(exc))}</p>")
        )

    cards = "".join(
        f"<figure class='card'>"
        f"<a href='/assets/{quote(hit.asset_id, safe='')}/image' target='_blank'>"
        f"<img src='/assets/{quote(hit.asset_id, safe='')}/image' loading='lazy'"
        f" alt='{html.escape(hit.caption)}'></a>"
        f"<figcaption><span class='score'>{hit.score:.4f}</span>"
        f"<span class='caption'>{html.escape(hit.caption)}</span>"
        f"<code>{html.escape(hit.asset_id)}</code></figcaption>"
        f"</figure>"
        for hit in resp.hits
    )
    meta = (
        f"<p class='meta'>{len(resp.hits)} results for "
        f"&ldquo;{html.escape(q)}&rdquo; &middot; strategy {html.escape(resp.strategy)}"
        f" &middot; {resp.latency_ms:.0f} ms</p>"
    )
    grid = f"<div class='grid'>{cards}</div>" if cards else "<p class='empty'>no results</p>"
    return HTMLResponse(_ui_page(page + meta + grid))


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


@app.get(
    "/assets/{asset_id}/image",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def asset_image(asset_id: str) -> Response:
    """Serve the source image behind an asset id.

    The index stores coordinates, not bytes, so the image is decoded back
    out of the dataset's cached parquet shard on demand. Only assets from
    the configured dataset are served, so an arbitrary id cannot be used to
    pull unrelated files from the Hub.
    """
    allowed_prefix = settings.dataset.replace("/", "~") + ":"
    if not asset_id.startswith(allowed_prefix):
        raise HTTPException(status_code=404, detail=f"unknown asset {asset_id!r}")

    try:
        asset = load_asset(asset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - upstream read failure
        raise HTTPException(status_code=502, detail=f"could not read asset: {exc}") from exc

    buffer = io.BytesIO()
    asset.image.save(buffer, "JPEG", quality=90)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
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


@app.get("/mlflow/status")
def mlflow_status():
    """Report whether search tracing / evaluation logging is live."""
    st = mlflow_tracking.status()
    return {
        "mlflow_installed": st["mlflow_installed"],
        "enabled": st["enabled"],
        "tracing_enabled": mlflow_tracking.tracing_enabled(),
        "tracking_uri": st["tracking_uri"],
        "experiment": st["experiment"],
        "experiment_id": st["experiment_id"],
    }
