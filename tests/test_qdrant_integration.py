"""Integration tests against a live Qdrant server.

Marked ``integration`` — they need ``docker compose up -d`` first. The rest of
the suite runs with no external dependencies.
"""

from __future__ import annotations

import os
import uuid

import pytest
from qdrant_client import models

from mmsearch.schema import ensure_dense_collection, ensure_rerank_collection, make_client

QDRANT_URL = os.getenv("MM_QDRANT_URL", "http://localhost:6340")

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client():
    if not os.getenv("MM_RUN_INTEGRATION"):
        pytest.skip("set MM_RUN_INTEGRATION=1 to run integration tests")
    return make_client(QDRANT_URL)


@pytest.fixture(scope="module")
def collections(client):
    suffix = uuid.uuid4().hex[:8]
    dense = f"test_dense_{suffix}"
    rerank = f"test_rerank_{suffix}"
    ensure_dense_collection(client, dense, siglip_dim=8, siglip_text_dim=8, datatype="float32")
    ensure_rerank_collection(client, rerank, colbert_dim=4, datatype="float32")
    yield dense, rerank
    for name in (dense, rerank):
        if client.collection_exists(name):
            client.delete_collection(name)


def test_collection_schema_has_both_named_vectors(client, collections):
    dense, _ = collections
    info = client.get_collection(dense)
    assert set(info.config.params.vectors.keys()) == {"siglip", "siglip_text"}
    assert info.config.params.vectors["siglip"].size == 8


def test_rerank_collection_has_no_hnsw(client, collections):
    _, rerank = collections
    info = client.get_collection(rerank)
    params = info.config.params.vectors["colbert"]
    assert params.multivector_config is not None
    assert params.hnsw_config.m == 0


def test_text_index_has_bm25_scoring(client, collections):
    dense, _ = collections
    info = client.get_collection(dense)
    schema = info.payload_schema or {}
    assert "caption" in schema
    assert schema["caption"].params.scoring is not None


def test_dense_and_text_queries_both_return_the_point(client, collections):
    dense, _ = collections
    client.upsert(
        collection_name=dense,
        points=[
            models.PointStruct(
                id=1,
                vector={"siglip": [1.0] + [0.0] * 7, "siglip_text": [1.0] + [0.0] * 7},
                payload={"caption": "a horse running on the beach", "asset_id": "a1"},
            )
        ],
    )

    dense_hit = client.query_points(
        collection_name=dense, query=[1.0] + [0.0] * 7, using="siglip", limit=1
    ).points
    assert len(dense_hit) == 1

    text_hit = client.query_points(
        collection_name=dense,
        query=models.TextQuery(text="horse"),
        using="caption",
        limit=1,
    ).points
    assert len(text_hit) == 1
    assert text_hit[0].payload["asset_id"] == "a1"


def test_hybrid_rrf_fuses_both_legs(client, collections):
    dense, _ = collections
    client.upsert(
        collection_name=dense,
        points=[
            models.PointStruct(
                id=10,
                vector={"siglip": [1.0] + [0.0] * 7, "siglip_text": [1.0] + [0.0] * 7},
                payload={"caption": "horse beach", "asset_id": "horse"},
            ),
            models.PointStruct(
                id=11,
                vector={"siglip": [0.0, 1.0] + [0.0] * 6, "siglip_text": [0.0, 1.0] + [0.0] * 6},
                payload={"caption": "dog snow", "asset_id": "dog"},
            ),
        ],
    )

    result = client.query_points(
        collection_name=dense,
        prefetch=[
            models.Prefetch(query=models.TextQuery(text="horse"), using="caption", limit=10),
            models.Prefetch(query=[1.0] + [0.0] * 7, using="siglip", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=2,
    ).points
    assert len(result) == 2
    # The item matching both legs must win.
    assert result[0].payload["asset_id"] == "horse"


def test_multivector_maxsim_query_works(client, collections):
    _, rerank = collections
    client.upsert(
        collection_name=rerank,
        points=[
            models.PointStruct(
                id=1,
                vector={"colbert": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]},
                payload={"asset_id": "a1"},
            )
        ],
    )
    result = client.query_points(
        collection_name=rerank,
        query=[[1.0, 0.0, 0.0, 0.0]],
        using="colbert",
        limit=1,
    ).points
    assert len(result) == 1


def test_recommendation_api_finds_similar_items(client, collections):
    """Image-to-image via the recommendation API, seeded by point id.

    `RecommendInput` takes a point id in `positive` and has no `limit`
    field — the result count comes from the outer query's limit.
    """
    dense, _ = collections
    client.upsert(
        collection_name=dense,
        points=[
            models.PointStruct(
                id=1,
                vector={"siglip": [1.0] + [0.0] * 7, "siglip_text": [1.0] + [0.0] * 7},
                payload={"caption": "horse", "asset_id": "horse"},
            ),
            models.PointStruct(
                id=2,
                vector={"siglip": [0.99] + [0.0] * 7, "siglip_text": [0.99] + [0.0] * 7},
                payload={"caption": "pony", "asset_id": "pony"},
            ),
            models.PointStruct(
                id=3,
                vector={"siglip": [0.0, 1.0] + [0.0] * 6, "siglip_text": [0.0, 1.0] + [0.0] * 6},
                payload={"caption": "dog", "asset_id": "dog"},
            ),
        ],
    )
    result = client.query_points(
        collection_name=dense,
        query=models.RecommendQuery(recommend=models.RecommendInput(positive=[1])),
        using="siglip",
        limit=3,
    ).points
    ids = [p.payload["asset_id"] for p in result]
    # The recommendation API may include the positive example itself, but
    # "pony" (nearest neighbour) must rank above "dog" (orthogonal).
    assert ids.index("pony") < ids.index("dog")


def test_asset_id_lookup_via_scroll_filter(client, collections):
    """The `similar` strategy resolves an asset_id string to a point id."""
    dense, _ = collections
    client.upsert(
        collection_name=dense,
        points=[
            models.PointStruct(
                id=42,
                vector={"siglip": [1.0] + [0.0] * 7, "siglip_text": [1.0] + [0.0] * 7},
                payload={"caption": "cat", "asset_id": "dataset:shard:0:42"},
            )
        ],
    )
    found = client.scroll(
        collection_name=dense,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="asset_id", match=models.MatchValue(value="dataset:shard:0:42")
                )
            ]
        ),
        limit=1,
        with_vectors=["siglip"],
        with_payload=True,
    )[0]
    assert len(found) == 1
    assert found[0].id == 42
    assert "siglip" in found[0].vector
