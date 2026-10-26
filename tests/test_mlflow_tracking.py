"""Tests for the MLflow dataset wiring.

The tracking module is best-effort by design: every entry point must degrade
to a no-op rather than fail a search or an evaluation. These tests pin that
contract without needing a tracking server.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mmsearch import mlflow_tracking


@pytest.fixture(autouse=True)
def _reset_tracking_state():
    """Configure() memoises into a module global; leaks between tests."""
    saved = dict(mlflow_tracking._state)
    mlflow_tracking._state.update(
        configured=False, enabled=False, reachable=False, retry_at=0.0
    )
    yield
    mlflow_tracking._state.clear()
    mlflow_tracking._state.update(saved)


def test_ensure_golden_dataset_is_a_noop_without_tracking(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "enabled", lambda: False)
    records = [{"inputs": {"query": "a dog"}, "expectations": {"relevant_asset_ids": ["a"]}}]
    assert mlflow_tracking.ensure_golden_dataset("golden", records) is None


def test_ensure_golden_dataset_ignores_an_empty_record_list(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "enabled", lambda: True)
    assert mlflow_tracking.ensure_golden_dataset("golden", []) is None


class _FakeEngine:
    """One search per golden case: the best hit is listed first for hits."""

    def __init__(self, assets):
        self.assets = assets

    def search(self, req):
        from mmsearch.strategies import SearchHit, SearchResponse

        asset = self.assets.get(req.text)
        hits = [SearchHit(id=asset, score=0.9, payload={}, asset_id=asset)]
        return SearchResponse(hits=hits, strategy=req.strategy, latency_ms=1.0)


def test_trace_query_is_untraced_without_tracking(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "enabled", lambda: False)
    called = []
    response, trace_id, span_id = mlflow_tracking.trace_query(
        "run-1", query="a dog", strategy="dense", fn=lambda: called.append(1) or "response"
    )
    assert (response, trace_id, span_id) == ("response", None, None)
    assert called == [1]


def test_trace_query_is_untraced_without_a_run(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "enabled", lambda: True)
    response, trace_id, span_id = mlflow_tracking.trace_query(
        None, query="a dog", strategy="dense", fn=lambda: "response"
    )
    assert (response, trace_id, span_id) == ("response", None, None)


def test_evaluate_strategy_traces_every_query_and_logs_its_scores(monkeypatch):
    """A run with metrics but no per-query traces has an empty Evaluations tab."""
    from mmsearch import evaluate

    traced = []

    def fake_trace_query(run_id, *, query, strategy, fn):
        traced.append((run_id, query, strategy))
        return fn(), f"tr-{len(traced)}", "span-1"

    logged = {}
    monkeypatch.setattr(mlflow_tracking, "trace_query", fake_trace_query)
    monkeypatch.setattr(
        mlflow_tracking,
        "log_query_scores",
        lambda records, *, run_id: logged.update(records=records, run_id=run_id),
    )

    golden = [
        evaluate.GoldenCase(query="a dog", relevant_ids={"a"}),
        evaluate.GoldenCase(query="a cat", relevant_ids={"b"}),
    ]
    result = evaluate.evaluate_strategy(
        _FakeEngine({"a dog": "a", "a cat": "c"}),
        golden,
        strategy="dense",
        n_boot=10,
        trace_run_id="run-7",
    )

    assert [t[1] for t in traced] == ["a dog", "a cat"]
    assert logged["run_id"] == "run-7"
    assert len(logged["records"]) == 2
    trace_id, span_id, scores = logged["records"][0]
    assert (trace_id, span_id) == ("tr-1", "span-1")
    assert scores["hit_at_1"] == 1.0
    assert set(scores) == {"hit_at_1", "reciprocal_rank", "ndcg_at_10"}
    assert result.recall_at[1] == 0.5


# ---------------------------------------------------------------------------
# Span decoration and reachability retry
# ---------------------------------------------------------------------------
# On mlflow 3.17.2 ``get_current_context()`` returns an OpenTelemetry context
# with no ``span``/``trace`` attribute, so the old code silently no-opped and
# live search spans carried only mlflow's own keys.


class _RecordingSpan:
    def __init__(self, trace_id="tr-1"):
        self.trace_id = trace_id
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


def test_set_span_attributes_uses_the_active_span(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    span = _RecordingSpan()
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(get_current_active_span=lambda: span),
    )

    mlflow_tracking.set_span_attributes({"search.hits": 3, "search.strategy": "dense"})

    assert span.attributes == {"search.hits": 3, "search.strategy": "dense"}


def test_set_span_attributes_is_a_noop_without_an_active_span(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking, "mlflow", SimpleNamespace(get_current_active_span=lambda: None)
    )
    mlflow_tracking.set_span_attributes({"search.hits": 3})  # must not raise


def test_current_trace_id_reads_the_active_span(monkeypatch):
    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(get_current_active_span=lambda: _RecordingSpan("tr-9")),
    )
    assert mlflow_tracking.current_trace_id() == "tr-9"


def test_trace_call_remembers_the_trace_id(monkeypatch):
    """A trace whose id is never stored is only findable by racing search."""
    span = _RecordingSpan("tr-9")
    fake = SimpleNamespace(
        trace=lambda name, span_type: (lambda fn: fn),
        get_current_active_span=lambda: span,
    )
    monkeypatch.setattr(mlflow_tracking, "mlflow", fake)
    monkeypatch.setattr(mlflow_tracking, "_traced_call", None)
    monkeypatch.setattr(mlflow_tracking, "_last_active_trace_id", None)
    monkeypatch.setattr(mlflow_tracking, "enabled", lambda: True)

    response = mlflow_tracking.trace_call(
        lambda: SimpleNamespace(
            strategy="dense", latency_ms=1.5, hits=[], candidates_considered=0
        )
    )

    assert response.strategy == "dense"
    assert span.attributes["search.strategy"] == "dense"
    assert mlflow_tracking.get_last_active_trace_id() == "tr-9"


def test_configure_retries_after_a_failed_probe(monkeypatch):
    """A probe failure at boot must not disable tracking until restart."""

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="1")

    monkeypatch.setattr(mlflow_tracking, "_MLFLOW_AVAILABLE", True)
    monkeypatch.setattr(
        mlflow_tracking,
        "mlflow",
        SimpleNamespace(
            set_tracking_uri=lambda uri: None,
            MlflowClient=FakeClient,
            set_experiment=lambda **kwargs: None,
        ),
    )
    probes = []

    def down(client, timeout):
        probes.append(1)
        raise OSError("connection refused")

    monkeypatch.setattr(mlflow_tracking, "_probe", down)
    assert mlflow_tracking.configure("http://example:5000") is False

    # Inside the retry window: no second probe, so a down server does not add
    # its timeout to every search.
    assert mlflow_tracking.configure("http://example:5000") is False
    assert len(probes) == 1

    # Once the window has passed, the next call re-probes and comes up.
    monkeypatch.setattr(mlflow_tracking, "_probe", lambda client, timeout: None)
    mlflow_tracking._state["retry_at"] = 0.0
    assert mlflow_tracking.configure("http://example:5000") is True
    assert mlflow_tracking.enabled()

