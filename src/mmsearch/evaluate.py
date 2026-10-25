"""Retrieval quality evaluation.

Retrieval quality is measured, not asserted. The dataset supplies its own
ground truth (each caption describes exactly one image), so the golden set is
free and unbiased by construction.

The diagnostic order follows the Qdrant search-quality skill — cheapest
check first, so a regression is attributed to the right layer:

1. **Exact search.** If exact search is bad, the model or the data is at
   fault, not Qdrant's index configuration.
2. **Approximate vs exact.** Isolates HNSW tuning from everything else.
3. **Strategy comparison.** Confirms fusion actually beats each leg alone.

Metrics:

* **Recall@k** — did the correct image appear at all (the metric that matters
  for RAG-style consumption).
* **MRR@10** — how high the correct image ranked.
* **nDCG@10** — graded ranking quality.
"""

from __future__ import annotations

import functools
import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class GoldenCase:
    """One labelled query."""

    query: str
    relevant_ids: set[str]
    asset_ids: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    strategy: str
    n_queries: int
    recall_at: dict[int, float]
    mrr_at_10: float
    ndcg_at_10: float
    latency_ms_mean: float
    latency_ms_p95: float
    ann_recall_at_10: float | None = None
    recall_at_ci: dict[int, tuple[float, float]] = field(default_factory=dict)
    mrr_at_10_ci: tuple[float, float] | None = None
    ndcg_at_10_ci: tuple[float, float] | None = None

    @staticmethod
    def _ci(bounds: tuple[float, float] | None) -> str:
        return f" [{bounds[0]:.3f},{bounds[1]:.3f}]" if bounds else ""

    def summary(self) -> str:
        recalls = "  ".join(
            f"R@{k}={v:.3f}{self._ci(self.recall_at_ci.get(k))}"
            for k, v in sorted(self.recall_at.items())
        )
        ann = (
            f"  ann_recall@10={self.ann_recall_at_10:.3f}"
            if self.ann_recall_at_10 is not None
            else ""
        )
        return (
            f"{self.strategy:<22} {self.n_queries:>5}q  {recalls}  "
            f"MRR@10={self.mrr_at_10:.3f}{self._ci(self.mrr_at_10_ci)}  "
            f"nDCG@10={self.ndcg_at_10:.3f}  "
            f"lat={self.latency_ms_mean:.1f}ms{ann}"
        )


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items found in the top k.

    For the single-golden-item case this is 1.0 if the correct item appears
    anywhere in the top k, else 0.0.
    """
    if not relevant:
        return 0.0
    if not retrieved:
        return 0.0
    hit = len(set(retrieved[:k]) & relevant)
    return hit / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1/rank of the first relevant item (0 if not found)."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    """Normalized discounted cumulative gain.

    Binary relevance: a retrieved item is either relevant or not. IDCG assumes
    the ideal ranking puts all relevant items at the top.
    """
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant
    )
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def eval_run_name(strategy: str, params: dict[str, Any]) -> str:
    """The run name an evaluation with these settings gets.

    Kept separate from :func:`log_to_mlflow` because the run has to exist
    *before* the queries are traced, and its name depends on the strategy and
    the split, not on the metrics.
    """
    run_name = strategy
    if params.get("split"):
        run_name += f"-{params['split']}"
    if params.get("weights_lexical") is not None:
        run_name += f"-w{params['weights_lexical']}:{params.get('weights_dense')}"
    return run_name


def log_to_mlflow(
    result: EvalResult,
    params: dict[str, Any],
    tags: dict[str, Any] | None = None,
    dataset: str | None = None,
    run_id: str | None = None,
) -> str | None:
    """Log an evaluation result to MLflow as a run.

    The metric names are the same ones the CLI prints, so a run in the
    MLflow UI can be read straight against a terminal transcript. ``dataset``
    is the name of the managed golden-set dataset to link as the run's input,
    which is what makes the experiment's Datasets tab list the run. Returns
    the run id, or None when tracking is off.

    Pass ``run_id`` when the run was already created (and its queries traced)
    before the metrics were known; the metrics and late params are then added
    to that run instead of a new one.
    """
    from mmsearch import mlflow_tracking

    metrics: dict[str, Any] = {f"recall_at_{k}": v for k, v in result.recall_at.items()}
    metrics["mrr_at_10"] = result.mrr_at_10
    metrics["ndcg_at_10"] = result.ndcg_at_10
    metrics["latency_ms_mean"] = result.latency_ms_mean
    metrics["latency_ms_p95"] = result.latency_ms_p95
    if result.ann_recall_at_10 is not None:
        metrics["ann_recall_at_10"] = result.ann_recall_at_10
    for k, (lo, hi) in result.recall_at_ci.items():
        metrics[f"recall_at_{k}_ci_low"] = lo
        metrics[f"recall_at_{k}_ci_high"] = hi
    if result.mrr_at_10_ci is not None:
        metrics["mrr_at_10_ci_low"], metrics["mrr_at_10_ci_high"] = result.mrr_at_10_ci
    if result.ndcg_at_10_ci is not None:
        metrics["ndcg_at_10_ci_low"], metrics["ndcg_at_10_ci_high"] = result.ndcg_at_10_ci

    all_params = dict(params)
    all_params["strategy"] = result.strategy
    all_params["n_queries"] = result.n_queries
    if dataset:
        all_params["golden_dataset"] = dataset

    if run_id:
        mlflow_tracking.finish_eval_run(run_id, metrics=metrics, params=all_params)
        return run_id

    return mlflow_tracking.log_eval_run(
        run_name=eval_run_name(result.strategy, all_params),
        params=all_params,
        metrics=metrics,
        tags={**(tags or {}), "kind": "eval"},
        dataset=dataset,
    )


def bootstrap_ci(
    per_query: dict[str, list[float]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """95% percentile bootstrap confidence interval for each metric's mean.

    A mean over a few hundred queries carries sampling noise: at 150 queries
    a 1-2 point gap between strategies is well inside it, and a weight sweep
    picks its maximum by exactly such gaps. Resampling queries with
    replacement turns that noise into an interval instead of an unstated
    assumption. The seed is fixed so the resampling itself is reproducible;
    the underlying per-query scores can still move slightly with ANN
    tie-breaking.
    """
    n = len(next(iter(per_query.values()), []))
    if n == 0:
        return {name: (0.0, 0.0) for name in per_query}

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {name: [] for name in per_query}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        for name, values in per_query.items():
            samples[name].append(sum(values[i] for i in idx) / n)

    lo_i = int(0.025 * (n_boot - 1))
    hi_i = int(0.975 * (n_boot - 1))
    out: dict[str, tuple[float, float]] = {}
    for name, values in samples.items():
        values.sort()
        out[name] = (values[lo_i], values[hi_i])
    return out


def evaluate_strategy(
    engine,
    golden: list[GoldenCase],
    *,
    strategy: str,
    ks: list[int] | None = None,
    fusion: str = "rrf",
    using: str = "siglip",
    limit: int = 10,
    check_ann: bool = False,
    weights: list[float] | None = None,
    n_boot: int = 1000,
    trace_run_id: str | None = None,
) -> EvalResult:
    """Run a strategy over the golden set and score it.

    When ``trace_run_id`` names an MLflow run, every query is traced inside a
    span associated with that run and its per-query metrics are logged as
    assessments on that trace. That is what fills the run's Evaluations tab:
    a run whose metrics exist but whose queries were never traced has an empty
    tab, because there is nothing per-query to show.
    """
    from mmsearch.strategies import SearchRequest

    ks = ks or [1, 5, 10]
    recalls = {k: 0.0 for k in ks}
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []
    ann_overlap_sum = 0.0
    traced: list[tuple[str | None, str | None, dict[str, float]]] = []
    per_query: dict[str, list[float]] = {
        **{f"recall_at_{k}": [] for k in ks},
        "mrr_at_10": [],
        "ndcg_at_10": [],
    }

    for case in golden:
        req = SearchRequest(
            text=case.query,
            strategy=strategy,
            limit=limit,
            fusion=fusion,
            using=using,
            rrf_weights=weights,
        )
        if trace_run_id:
            from mmsearch import mlflow_tracking

            resp, trace_id, span_id = mlflow_tracking.trace_query(
                trace_run_id,
                query=case.query,
                strategy=strategy,
                fn=functools.partial(engine.search, req),
            )
        else:
            resp, trace_id, span_id = engine.search(req), None, None
        retrieved = [h.asset_id for h in resp.hits if h.asset_id]
        latencies.append(resp.latency_ms)

        for k in ks:
            value = recall_at_k(retrieved, case.relevant_ids, k)
            recalls[k] += value
            per_query[f"recall_at_{k}"].append(value)
        rr = reciprocal_rank(retrieved, case.relevant_ids)
        rr_sum += rr
        per_query["mrr_at_10"].append(rr)
        ndcg = ndcg_at_k(retrieved, case.relevant_ids, k=10)
        ndcg_sum += ndcg
        per_query["ndcg_at_10"].append(ndcg)
        if trace_id:
            traced.append(
                (
                    trace_id,
                    span_id,
                    {
                        "hit_at_1": recall_at_k(retrieved, case.relevant_ids, 1),
                        "reciprocal_rank": rr,
                        "ndcg_at_10": ndcg,
                    },
                )
            )

        # ANN-vs-exact: the same query run twice — once approximate, once
        # with exact=true. The overlap between the two result lists is the
        # ANN recall of the index. If it is high, the index is not the
        # problem and quality issues belong to the model or the data.
        if check_ann:
            exact_req = SearchRequest(
                text=case.query,
                strategy=strategy,
                limit=limit,
                fusion=fusion,
                using=using,
                exact=True,
                rrf_weights=weights,
            )
            exact_resp = engine.search(exact_req)
            approx_ids = [h.id for h in resp.hits][:10]
            exact_ids = [h.id for h in exact_resp.hits][:10]
            if exact_ids:
                overlap = len(set(approx_ids) & set(exact_ids)) / len(exact_ids)
                ann_overlap_sum += overlap

    n = max(len(golden), 1)
    latencies.sort()
    p95 = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)] if latencies else 0.0

    ci = bootstrap_ci(per_query, n_boot=n_boot) if golden else {}

    result = EvalResult(
        strategy=strategy if fusion == "rrf" else f"{strategy}/{fusion}",
        n_queries=len(golden),
        recall_at={k: v / n for k, v in recalls.items()},
        mrr_at_10=rr_sum / n,
        ndcg_at_10=ndcg_sum / n,
        latency_ms_mean=sum(latencies) / n,
        latency_ms_p95=p95,
        recall_at_ci={k: ci[f"recall_at_{k}"] for k in ks} if ci else {},
        mrr_at_10_ci=ci.get("mrr_at_10"),
        ndcg_at_10_ci=ci.get("ndcg_at_10"),
    )
    if check_ann:
        result.ann_recall_at_10 = ann_overlap_sum / n
    if traced:
        from mmsearch import mlflow_tracking

        mlflow_tracking.log_query_scores(traced, run_id=trace_run_id)
    return result


def build_golden_set(assets, captions_per_asset: int = 1) -> list[GoldenCase]:
    """Turn *held-out* human captions into labelled queries.

    ``asset.caption`` is ``caption_0``: the exact string stored in the
    ``caption`` payload field and indexed with BM25. Using it as a query lets
    the lexical leg of ``hybrid`` match the indexed text verbatim, which
    inflated hybrid R@1 from 0.733 to 0.867 in a direct comparison. Queries
    therefore come only from ``alt_captions`` — captions the index has never
    seen. Assets without alt captions are skipped rather than silently
    falling back to the indexed caption.

    ``captions_per_asset`` caps the number of held-out queries per asset
    (Flickr8k supplies five captions: one indexed plus four held out).
    """
    golden: list[GoldenCase] = []
    for asset in assets:
        held_out = getattr(asset, "alt_captions", None) or []
        for alt in held_out[:captions_per_asset]:
            golden.append(
                GoldenCase(
                    query=alt,
                    relevant_ids={asset.asset_id},
                    asset_ids=[asset.asset_id],
                )
            )
    return golden


def golden_to_records(golden: list[GoldenCase]) -> list[dict]:
    """Convert golden cases into MLflow evaluation-dataset records.

    MLflow's managed datasets use ``inputs`` for what is fed to the system
    under test and ``expectations`` for the ground truth. Here the input is
    the query text and the expectation is the set of asset ids that count as
    a correct hit, which is exactly what the retriever is scored against.
    Storing it in MLflow means the Datasets tab shows the queries a run was
    measured on, instead of a run that only carries aggregate metrics.
    """
    return [
        {
            "inputs": {"query": case.query},
            "expectations": {"relevant_asset_ids": sorted(case.relevant_ids)},
        }
        for case in golden
    ]


def records_to_golden(records: list[dict[str, Any]]) -> list[GoldenCase]:
    """Rebuild golden cases from MLflow evaluation-dataset records.

    Malformed records are skipped rather than fatal: a dataset may have been
    edited in the UI, and one bad row should not invalidate an evaluation.
    """
    golden: list[GoldenCase] = []
    for record in records:
        query = (record.get("inputs") or {}).get("query")
        ids = (record.get("expectations") or {}).get("relevant_asset_ids") or []
        if not query or not ids:
            continue
        golden.append(
            GoldenCase(
                query=query,
                relevant_ids=set(ids),
                asset_ids=sorted(ids),
            )
        )
    return golden


def load_golden_dataset(name: str) -> list[GoldenCase]:
    """Load a golden set stored as an MLflow managed evaluation dataset.

    Evaluating against a stored dataset decouples the experiment from the
    corpus: no Hugging Face download, no image decode, and the same query set
    is reused by every run that references it. ``dataset sync`` writes those
    datasets from the corpus.
    """
    from mmsearch import mlflow_tracking

    records = mlflow_tracking.dataset_records(name)
    if records is None:
        raise ValueError(
            f"golden dataset {name!r} not found; run `mmsearch dataset sync`, "
            "`mmsearch dataset list`, and make sure MLflow is reachable "
            "(`--no-mlflow` disables dataset reads too)"
        )
    golden = records_to_golden(records)
    if not golden:
        raise ValueError(f"golden dataset {name!r} has no usable records")
    return golden


def split_golden(golden: list[GoldenCase], mode: str) -> list[GoldenCase]:
    """Split the golden set by *asset*, not by query.

    Splitting on assets matters: an image's five captions describe the same
    picture, so splitting on queries would leak the same image into both
    halves and inflate the held-out numbers.
    """
    if mode == "all":
        return golden

    # Assign each asset to a bucket first, then keep every query whose asset
    # lands in the requested bucket. Assigning per query instead would keep
    # only the first caption of each asset and drop the rest.
    #
    # The parity must be taken over *assets*, not over queries: with an even
    # number of captions per asset, every asset's first query falls on an odd
    # query index, and an ``order % 2`` over queries puts the entire set in
    # one half.
    asset_order: list[str] = []
    for case in golden:
        for aid in case.asset_ids:
            if aid not in asset_order:
                asset_order.append(aid)
    buckets = {
        aid: ("tune" if index % 2 == 0 else "holdout")
        for index, aid in enumerate(asset_order)
    }

    keep: list[GoldenCase] = []
    for case in golden:
        for aid in case.asset_ids:
            if buckets.get(aid) == mode:
                keep.append(case)
                break
    return keep
