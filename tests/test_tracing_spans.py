"""Tests for child spans.

A search trace is only useful if it says *which stage* was slow or empty. The
spans must therefore nest under the traced call, describe the stage that ran,
carry the query and the ids it returned — and never change the search result.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from mmsearch import mlflow_tracking
from mmsearch.strategies import SearchEngine, SearchRequest


class _Span:
    def __init__(self, name: str):
        self.name = name
        self.attributes: dict = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_attributes(self, attributes):
        self.attributes.update(attributes)


class _SpanCM:
    def __init__(self, span: _Span):
        self.span = span
        self.exited = None

    def __enter__(self):
        return self.span

    def __exit__(self, *exc_info):
        self.exited = exc_info
        return False


class _FakeClient:
    """Returns canned points, keyed by collection name."""

    def __init__(self, points_by_collection: dict[str, list]):
        self.points_by_collection = points_by_collection
        self.calls: list[tuple[str, dict]] = []

    def query_points(self, collection_name, **kwargs):
        self.calls.append((collection_name, kwargs))
        return SimpleNamespace(points=self.points_by_collection[collection_name])

    def scroll(self, *args, **kwargs):
        return (self.points_by_collection.get("seed", []), None)

    def query_points_groups(self, collection_name, **kwargs):
        return SimpleNamespace(
            groups=[
                SimpleNamespace(hits=[p]) for p in self.points_by_collection[collection_name]
            ]
        )


class _FakeEncoder:
    def encode_text(self, texts):
        return np.array([[0.1, 0.2]] * len(texts))

    def encode_images(self, images):
        return np.array([[0.1, 0.2]] * len(images))


class _FakeColbert:
    def embed_query(self, text):
        return np.array([[1.0, 0.0], [0.0, 1.0]])


def _point(point_id, asset_id="a"):
    return SimpleNamespace(id=point_id, score=0.5, payload={"asset_id": asset_id, "caption": "c"})


@pytest.fixture
def spans(monkeypatch):
    """Capture child spans instead of talking to MLflow."""
    recorded: list[_Span] = []

    @contextmanager
    def fake_child_span(name, *, span_type="CHAIN", attributes=None):
        span = _Span(name)
        span.attributes.update({k: v for k, v in (attributes or {}).items() if v is not None})
        recorded.append(span)
        yield span

    monkeypatch.setattr(mlflow_tracking, "child_span", fake_child_span)
    return recorded


def _engine(client, *, colbert=None):
    return SearchEngine(
        client,
        dense_collection="dense",
        rerank_collection="rerank",
        encoder=_FakeEncoder(),
        colbert=colbert,
        default_weights=[0.1, 0.9],
    )


# -- child_span itself -------------------------------------------------------


def test_child_span_is_a_noop_without_an_active_trace(monkeypatch):
    created = []
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(
            get_current_active_span=lambda: None,
            start_span=lambda **kwargs: created.append(kwargs),
        ),
    )

    with mlflow_tracking.child_span("dense") as span:
        assert span is None
    assert created == []  # must not start a new root trace


def test_child_span_opens_under_the_active_trace_and_carries_attributes(monkeypatch):
    span = _Span("dense")
    cm = _SpanCM(span)
    calls = []
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(
            get_current_active_span=lambda: object(),
            start_span=lambda **kwargs: calls.append(kwargs) or cm,
        ),
    )

    with mlflow_tracking.child_span(
        "dense", span_type="RETRIEVER", attributes={"search.hit_ids": [1], "skip": None}
    ) as child:
        assert child is span
        assert cm.exited is None  # span stays open for the whole block

    assert calls[0]["name"] == "dense"
    assert calls[0]["span_type"] == "RETRIEVER"
    assert span.attributes == {"search.hit_ids": [1]}
    assert cm.exited == (None, None, None)


def test_child_span_records_an_exception_and_re_raises(monkeypatch):
    span = _Span("dense")
    cm = _SpanCM(span)
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(
            get_current_active_span=lambda: object(), start_span=lambda **kwargs: cm
        ),
    )

    with pytest.raises(ValueError):
        with mlflow_tracking.child_span("dense"):
            raise ValueError("qdrant is down")

    assert cm.exited[0] is ValueError


# -- stages of each strategy -------------------------------------------------


def test_dense_search_traces_embed_and_dense_leg(spans):
    client = _FakeClient({"dense": [_point(1), _point(2)]})
    engine = _engine(client)

    response = engine._search(SearchRequest(text="a dog", strategy="dense"))

    assert [s.name for s in spans] == ["embed", "dense"]
    assert spans[0].attributes["search.modality"] == "text"
    assert spans[0].attributes["search.dim"] == 2
    assert spans[1].attributes["search.hit_ids"] == [1, 2]
    assert spans[1].attributes["search.using"] == "siglip"
    assert response.hits and response.strategy == "dense"


def test_hybrid_traces_one_fused_span_describing_both_legs(spans):
    """The legs are prefetches of one request: two spans would be a fiction."""
    client = _FakeClient({"dense": [_point(7)]})
    engine = _engine(client)

    engine._search(SearchRequest(text="a dog", strategy="hybrid"))

    assert [s.name for s in spans] == ["embed", "hybrid"]
    fused = spans[1]
    assert fused.attributes["search.legs"] == "lexical,dense"
    assert fused.attributes["search.lexical_query"] == "a dog"
    assert fused.attributes["search.fusion_weights"] == [0.1, 0.9]
    assert fused.attributes["search.hit_ids"] == [7]
    # One Qdrant request: the prefetches share it.
    assert len(client.calls) == 1
    assert len(client.calls[0][1]["prefetch"]) == 2


def test_rerank_traces_both_real_stages(spans):
    client = _FakeClient(
        {
            "dense": [_point(1), _point(2)],
            "rerank": [_point(2)],
        }
    )
    engine = _engine(client, colbert=_FakeColbert())

    response = engine._search(SearchRequest(text="a dog", strategy="rerank", limit=1))

    assert [s.name for s in spans] == ["embed", "dense", "rerank"]
    stage1, stage2 = spans[1], spans[2]
    assert stage1.attributes["search.stage"] == "1-candidates"
    assert stage1.attributes["search.candidates"] == 2
    assert stage1.attributes["search.hit_ids"] == [1, 2]
    assert stage2.attributes["search.text"] == "a dog"
    assert stage2.attributes["search.hit_ids"] == [2]
    assert response.candidates_considered == 2


def test_similar_traces_the_seed_and_the_recommendation(spans):
    client = _FakeClient({"seed": [_point(3)], "dense": [_point(3), _point(4)]})
    engine = _engine(client)

    response = engine._search(SearchRequest(asset_id="asset-3", strategy="similar"))

    assert [s.name for s in spans] == ["similar"]
    assert spans[0].attributes["search.seed_asset_id"] == "asset-3"
    assert spans[0].attributes["search.hit_ids"] == [4]  # seed excluded
    assert [h.id for h in response.hits] == [4]


def test_stage_failure_still_fails_the_search(spans):
    class _Broken(_FakeClient):
        def query_points(self, collection_name, **kwargs):
            raise RuntimeError("qdrant is down")

    engine = _engine(_Broken({"dense": []}))
    with pytest.raises(RuntimeError):
        engine._search(SearchRequest(text="a dog", strategy="dense"))
