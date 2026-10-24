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

import logging
import math
from dataclasses import dataclass, field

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

    def summary(self) -> str:
        recalls = "  ".join(f"R@{k}={v:.3f}" for k, v in sorted(self.recall_at.items()))
        ann = (
            f"  ann_recall@10={self.ann_recall_at_10:.3f}"
            if self.ann_recall_at_10 is not None
            else ""
        )
        return (
            f"{self.strategy:<22} {self.n_queries:>5}q  {recalls}  "
            f"MRR@10={self.mrr_at_10:.3f}  nDCG@10={self.ndcg_at_10:.3f}  "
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
) -> EvalResult:
    """Run a strategy over the golden set and score it."""
    from mmsearch.strategies import SearchRequest

    ks = ks or [1, 5, 10]
    recalls = {k: 0.0 for k in ks}
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []
    ann_overlap_sum = 0.0

    for case in golden:
        req = SearchRequest(
            text=case.query,
            strategy=strategy,
            limit=limit,
            fusion=fusion,
            using=using,
            rrf_weights=weights,
        )
        resp = engine.search(req)
        retrieved = [h.asset_id for h in resp.hits if h.asset_id]
        latencies.append(resp.latency_ms)

        for k in ks:
            recalls[k] += recall_at_k(retrieved, case.relevant_ids, k)
        rr_sum += reciprocal_rank(retrieved, case.relevant_ids)
        ndcg_sum += ndcg_at_k(retrieved, case.relevant_ids, k=10)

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

    result = EvalResult(
        strategy=strategy if fusion == "rrf" else f"{strategy}/{fusion}",
        n_queries=len(golden),
        recall_at={k: v / n for k, v in recalls.items()},
        mrr_at_10=rr_sum / n,
        ndcg_at_10=ndcg_sum / n,
        latency_ms_mean=sum(latencies) / n,
        latency_ms_p95=p95,
    )
    if check_ann:
        result.ann_recall_at_10 = ann_overlap_sum / n
    return result


def build_golden_set(assets, captions_per_asset: int = 1) -> list[GoldenCase]:
    """Turn the dataset's own caption/image pairs into labelled queries.

    Each image has several human captions. Any one of them is a valid
    natural-language query whose correct answer is that image — which is
    exactly a cross-modal retrieval task.
    """
    golden: list[GoldenCase] = []
    for asset in assets:
        golden.append(
            GoldenCase(
                query=asset.caption,
                relevant_ids={asset.asset_id},
                asset_ids=[asset.asset_id],
            )
        )
        if captions_per_asset > 1 and getattr(asset, "alt_captions", None):
            for alt in asset.alt_captions[: captions_per_asset - 1]:
                golden.append(
                    GoldenCase(
                        query=alt,
                        relevant_ids={asset.asset_id},
                        asset_ids=[asset.asset_id],
                    )
                )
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
    buckets: dict[str, str] = {}
    for order, case in enumerate(golden, start=1):
        for aid in case.asset_ids:
            if aid not in buckets:
                buckets[aid] = "tune" if order % 2 == 0 else "holdout"

    keep: list[GoldenCase] = []
    for case in golden:
        for aid in case.asset_ids:
            if buckets.get(aid) == mode:
                keep.append(case)
                break
    return keep
