"""Tests for the MLflow dataset wiring.

The tracking module is best-effort by design: every entry point must degrade
to a no-op rather than fail a search or an evaluation. These tests pin that
contract without needing a tracking server.
"""

from __future__ import annotations

from mmsearch import mlflow_tracking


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
