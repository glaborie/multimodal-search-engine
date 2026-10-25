"""API-level tests using FastAPI's TestClient.

These exercise the HTTP surface — routing, request parsing, response shape —
without needing a live Qdrant or a GPU. The engine is stubbed so the tests
stay fast and deterministic.
"""

from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mmsearch.api import app
from mmsearch.strategies import SearchHit, SearchResponse

ASSET_ID = "jxie~flickr8k:data~test-00000-of-00001-42a2661d12c73e48.parquet:3:75"


@pytest.fixture
def client(monkeypatch):
    """A TestClient whose engine returns canned results.

    The app's lifespan is deliberately NOT run: it would load the real
    SigLIP2 model onto the GPU. Instead the engine is replaced in the
    module-level state before any request is made. The TestClient is used
    without its context manager so the lifespan never fires.
    """
    import mmsearch.api as api_mod

    class FakeEngine:
        def __init__(self):
            self.last_request = None

        def search(self, req):
            self.last_request = req
            if req.strategy == "similar":
                if req.asset_id != ASSET_ID:
                    raise ValueError(f"seed asset {req.asset_id} not found")
                return SearchResponse(
                    hits=[
                        SearchHit(
                            id=2,
                            score=0.83,
                            payload={},
                            asset_id="other",
                            caption="A dog is playing in the deep snow .",
                            strategy="similar",
                        )
                    ],
                    strategy="similar",
                    latency_ms=12.3,
                    notes=["recommendation API seeded from an indexed asset"],
                )
            return SearchResponse(
                hits=[
                    SearchHit(
                        id=1,
                        score=0.54,
                        payload={"asset_id": ASSET_ID},
                        asset_id=ASSET_ID,
                        caption="A black dog and a brown dog in snow .",
                        strategy=req.strategy,
                    )
                ],
                strategy=req.strategy,
                latency_ms=9.9,
            )

    class FakeQdrant:
        """Minimal stand-in for the Qdrant client used by /health."""

        def info(self):
            class Info:
                version = "1.20.0"

            return Info()

    fake = FakeEngine()
    monkeypatch.setitem(api_mod._state, "engine", fake)
    monkeypatch.setitem(api_mod._state, "client", FakeQdrant())
    # No context manager: the lifespan would load the real model.
    yield TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_search_text_returns_hits(client):
    r = client.post("/search/text", json={"query": "dogs in snow", "strategy": "hybrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "hybrid"
    assert body["hits"][0]["caption"].startswith("A black dog")


def test_search_similar_post_form(client):
    """The POST form needs no escaping, even for ids containing slashes."""
    r = client.post("/search/similar", json={"asset_id": ASSET_ID, "limit": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "similar"
    assert body["hits"][0]["asset_id"] == "other"


def test_search_similar_get_query_form(client):
    r = client.get("/assets/similar", params={"asset_id": ASSET_ID, "limit": 3})
    assert r.status_code == 200
    assert r.json()["hits"][0]["caption"].startswith("A dog is playing")


def test_search_similar_unknown_asset_is_404(client):
    r = client.post("/search/similar", json={"asset_id": "does-not-exist"})
    assert r.status_code == 404


def test_search_image_accepts_base64(client):
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    r = client.post("/search/image", json={"image_base64": b64, "strategy": "dense"})
    assert r.status_code == 200
    assert r.json()["hits"][0]["asset_id"] == ASSET_ID


def test_search_image_rejects_garbage(client):
    r = client.post("/search/image", json={"image_base64": "not-an-image"})
    assert r.status_code == 400


def test_asset_image_rejects_other_datasets(client):
    """The route must not become a generic Hub file fetcher."""
    r = client.get("/assets/other~dataset:data~train.parquet:0:0/image")
    assert r.status_code == 404


def test_asset_image_rejects_malformed_id(client):
    r = client.get("/assets/not-an-asset-id/image")
    assert r.status_code == 404


def test_ui_renders_search_form(client):
    r = client.get("/ui")
    assert r.status_code == 200
    assert "name='q'" in r.text
    assert "name='strategy'" in r.text


def test_ui_renders_results_as_grid(client):
    r = client.get("/ui", params={"q": "dogs", "strategy": "dense", "limit": 5})
    assert r.status_code == 200
    assert "1 results" in r.text
    assert "A black dog and a brown dog in snow ." in r.text
    assert "/assets/" in r.text and "/image" in r.text


def test_ui_escapes_the_query(client):
    r = client.get("/ui", params={"q": "<script>alert(1)</script>"})
    assert r.status_code == 200
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;" in r.text
