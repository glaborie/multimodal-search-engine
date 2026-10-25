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
