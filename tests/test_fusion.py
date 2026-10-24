"""Tests for fusion-mode semantics.

The three fusion modes must build genuinely different queries, and the
default must be the *tuned* configuration rather than a synonym for
Qdrant's server default. Getting this wrong is silent: the strategy still
returns results, just the wrong ranking, and the metrics shift by a couple
of points in a way that looks like ordinary run-to-run noise.
"""

from __future__ import annotations

from mmsearch.strategies import SearchRequest, _fusion_query


def _kind(query) -> str:
    return type(query).__name__


def test_rrf_builds_qdrant_server_default():
    """`rrf` must delegate the weighting to the server, not pre-weight it."""
    q = _fusion_query(SearchRequest(fusion="rrf"), [0.3, 0.7], 2)
    assert _kind(q) == "FusionQuery"
    assert q.fusion.value == "rrf"


def test_rrf_weighted_builds_an_explicit_rrf_query():
    q = _fusion_query(SearchRequest(fusion="rrf_weighted"), [0.3, 0.7], 2)
    assert _kind(q) == "RrfQuery"
    assert q.rrf.weights == [0.3, 0.7]
    assert q.rrf.k == 2


def test_request_weights_override_the_engine_defaults():
    q = _fusion_query(SearchRequest(fusion="rrf_weighted", rrf_weights=[0.9, 0.1]), [0.3, 0.7], 2)
    assert q.rrf.weights == [0.9, 0.1]


def test_dbsf_builds_distribution_based_fusion():
    q = _fusion_query(SearchRequest(fusion="dbsf"), [0.3, 0.7], 2)
    assert _kind(q) == "FusionQuery"
    assert q.fusion.value == "dbsf"


def test_the_three_modes_are_distinguishable():
    modes = {
        m: _fusion_query(SearchRequest(fusion=m), [0.3, 0.7], 2)
        for m in ("rrf", "rrf_weighted", "dbsf")
    }
    # rrf and dbsf are both FusionQuery but differ in the enum member
    assert modes["rrf"].fusion.value != modes["dbsf"].fusion.value
    # rrf_weighted is a different class entirely
    assert _kind(modes["rrf_weighted"]) != _kind(modes["rrf"])


def test_default_request_uses_the_tuned_weights():
    """A request that never mentions fusion must get the tuned weights.

    Regression guard: an earlier version defaulted `fusion="rrf"` on the
    request and let the CLI's argparse default override it, so the "default"
    path silently used equal weights and lost ~8 points of Recall@1.
    """
    req = SearchRequest()
    assert req.fusion == "rrf_weighted"
    q = _fusion_query(req, [0.3, 0.7], 2)
    assert q.rrf.weights == [0.3, 0.7]


def test_no_weights_falls_back_to_the_server_default():
    """With nothing to weight by, do not fabricate an equal-weight RRF."""
    q = _fusion_query(SearchRequest(fusion="rrf_weighted"), None, 2)
    assert _kind(q) == "FusionQuery"
    assert q.fusion.value == "rrf"
