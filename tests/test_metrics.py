"""Tests for the retrieval metrics.

These are pure functions, so they run without Qdrant, a GPU or a network.
"""

from __future__ import annotations

import math

import pytest

from mmsearch.evaluate import (
    GoldenCase,
    bootstrap_ci,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_hit_at_rank_one():
    assert recall_at_k(["a", "b", "c"], {"a"}, 1) == 1.0


def test_recall_miss():
    assert recall_at_k(["b", "c"], {"a"}, 10) == 0.0


def test_recall_respects_k_cutoff():
    # 'a' is present but at position 3, outside top-2.
    assert recall_at_k(["b", "c", "a"], {"a"}, 2) == 0.0
    assert recall_at_k(["b", "c", "a"], {"a"}, 3) == 1.0


def test_recall_empty_inputs():
    assert recall_at_k([], {"a"}, 10) == 0.0
    assert recall_at_k(["a"], set(), 10) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["a"], {"a"}) == 1.0
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, k=10) == pytest.approx(1.0)


def test_ndcg_zero_when_nothing_relevant_returned():
    assert ndcg_at_k(["x", "y"], {"a"}, k=10) == 0.0


def test_ndcg_penalises_late_relevant():
    early = ndcg_at_k(["a", "b"], {"a"}, k=10)
    late = ndcg_at_k(["b", "a"], {"a"}, k=10)
    assert early > late


def test_ndcg_matches_hand_computation():
    # One relevant item at rank 2: DCG = 1/log2(3), IDCG = 1/log2(2) = 1.
    expected = (1 / math.log2(3)) / 1.0
    assert ndcg_at_k(["x", "a"], {"a"}, k=10) == pytest.approx(expected)


def test_golden_case_defaults():
    case = GoldenCase(query="q", relevant_ids={"a"})
    assert case.asset_ids == []


def test_bootstrap_ci_brackets_the_mean():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    lo, hi = bootstrap_ci({"m": values}, n_boot=200, seed=0)["m"]
    mean = sum(values) / len(values)
    assert lo <= mean <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_bootstrap_ci_is_deterministic():
    values = [1.0, 0.0, 1.0, 0.0, 1.0]
    assert bootstrap_ci({"m": values}, n_boot=100, seed=7) == bootstrap_ci(
        {"m": values}, n_boot=100, seed=7
    )


def test_bootstrap_ci_empty_metric():
    assert bootstrap_ci({}) == {}
    assert bootstrap_ci({"m": []}) == {"m": (0.0, 0.0)}
