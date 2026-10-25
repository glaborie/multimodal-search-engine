"""Query strategies.

Each strategy is a different *way of asking the index a question*, and each
one maps onto a distinct Qdrant capability. They are all selectable per
request so retrieval quality can be compared rather than assumed.

Capability -> strategy mapping:

=========================  ==========================================
Qdrant capability          Strategy
=========================  ==========================================
named vectors              ``dense`` (cross-modal, one shared space)
TextQuery + BM25 scoring   ``hybrid`` (lexical leg, fused server-side)
Fusion (RRF / DBSF)        ``hybrid`` (how the two legs are combined)
multivectors (MAX_SIM)     ``rerank`` (late interaction, second stage)
recommendation API         ``similar`` (image -> image)
MMR                        ``diverse`` (redundancy control)
grouping                   group results by a payload key
=========================  ==========================================
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)

FusionMode = Literal["rrf", "dbsf", "rrf_weighted", "formula"]
Strategy = Literal["dense", "hybrid", "rerank", "similar", "diverse"]


@dataclass
class SearchRequest:
    """A retrieval request, modality-agnostic."""

    text: str | None = None
    image: Any | None = None  # PIL.Image
    asset_id: str | None = None  # seed for `similar`
    strategy: Strategy = "hybrid"
    limit: int = 10
    # "rrf"        -> Qdrant's server-side default RRF (equal weights)
    # "rrf_weighted" -> explicit Rrf(k, weights), weights from the request
    #                  or the engine's tuned defaults
    # "dbsf"       -> distribution-based fusion (no parameters)
    fusion: FusionMode = "rrf_weighted"
    rrf_k: int = 2
    rrf_weights: list[float] | None = None
    candidate_limit: int = 100
    using: str = "siglip"
    filters: list[models.Condition] = field(default_factory=list)
    tags: list[str] | None = None
    source: str | None = None
    diversity: float = 0.5
    group_by: str | None = None
    exact: bool = False


@dataclass
class SearchHit:
    id: int | str
    score: float
    payload: dict
    asset_id: str | None = None
    caption: str | None = None
    strategy: str = ""


@dataclass
class SearchResponse:
    hits: list[SearchHit]
    strategy: str
    latency_ms: float
    candidates_considered: int = 0
    notes: list[str] = field(default_factory=list)


def _build_filter(req: SearchRequest) -> models.Filter | None:
    """Assemble the payload filter.

    Filtering and searching are different things: metadata goes in the payload
    for filtering, text content is served by the BM25 text index. Both are
    applied here — the filter narrows the corpus, the text query ranks it.
    """
    must: list[models.Condition] = list(req.filters)

    if req.tags:
        must.append(
            models.FieldCondition(
                key="tags",
                match=models.MatchAny(any=req.tags),
            )
        )
    if req.source:
        must.append(
            models.FieldCondition(key="source", match=models.MatchValue(value=req.source))
        )

    if not must:
        return None
    return models.Filter(must=must)


def _fusion_query(
    req: SearchRequest,
    default_weights: list[float] | None = None,
    default_k: int = 2,
) -> Any:
    """Build the outer query that fuses the prefetches.

    Note the ordering constraint: ``$score[i]`` indexes prefetches in
    declaration order, so the order of the ``prefetch`` list is part of the
    query's meaning when weights are used.
    """
    if req.fusion == "dbsf":
        return models.FusionQuery(fusion=models.Fusion.DBSF)
    if req.fusion == "rrf":
        # Qdrant's own default: equal weights, the server's own k.
        return models.FusionQuery(fusion=models.Fusion.RRF)
    weights = req.rrf_weights or default_weights
    if not weights:
        return models.FusionQuery(fusion=models.Fusion.RRF)
    return models.RrfQuery(rrf=models.Rrf(k=req.rrf_k or default_k, weights=weights))


class SearchEngine:
    """Executes search strategies against a Qdrant deployment."""

    def __init__(
        self,
        client: QdrantClient,
        *,
        dense_collection: str,
        rerank_collection: str,
        encoder=None,
        colbert=None,
        default_weights: list[float] | None = None,
        rrf_k: int = 2,
    ) -> None:
        self.client = client
        self.dense_collection = dense_collection
        self.rerank_collection = rerank_collection
        self.encoder = encoder
        self.colbert = colbert
        # Fusion weights are per-collection: they depend on the score
        # distributions of *these* retrievers, not on Qdrant in general.
        self.default_weights = default_weights
        self.rrf_k = rrf_k

    # -- helpers ------------------------------------------------------
    def _query_vector(self, req: SearchRequest) -> list[float] | None:
        """Embed the query into whichever space it belongs in.

        A text query and an image query are embedded by different SigLIP2
        towers but land in the *same* vector space — that is what makes
        cross-modal retrieval work at all.
        """
        if self.encoder is None:
            raise RuntimeError("no encoder configured for this engine")
        if req.text is not None:
            vec = self.encoder.encode_text([req.text])[0]
            return vec.tolist()
        if req.image is not None:
            vec = self.encoder.encode_images([req.image])[0]
            return vec.tolist()
        return None

    # -- strategies ---------------------------------------------------
    def search(self, req: SearchRequest) -> SearchResponse:
        """Run one search.

        Wrapped in an MLflow trace when tracking is enabled, so each request
        appears in the Traces tab with its strategy and latency. Tracing
        never changes the result and never fails the search.
        """
        from mmsearch import mlflow_tracking

        if not mlflow_tracking.tracing_enabled():
            return self._search(req)
        return mlflow_tracking.trace_call(self._search, req)

    def _search(self, req: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        notes: list[str] = []

        if req.strategy == "similar":
            return self._similar(req, started)
        if req.strategy == "rerank":
            return self._rerank(req, started, notes)

        vector = self._query_vector(req)
        if vector is None:
            raise ValueError("search needs either text, image, or asset_id")

        query_filter = _build_filter(req)
        search_params = models.SearchParams(exact=req.exact) if req.exact else None

        # --- hybrid: lexical + semantic fused in ONE request ---
        if req.strategy == "hybrid":
            # NOTE: Prefetch takes `filter`, not `query_filter` (the latter is
            # the QueryRequest-level kwarg). Verified against qdrant-client
            # 1.20.
            prefetch = [
                models.Prefetch(
                    query=models.TextQuery(text=req.text) if req.text else models.TextQuery(text=""),
                    using="caption",
                    limit=req.candidate_limit,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=vector,
                    using=req.using,
                    limit=req.candidate_limit,
                    filter=query_filter,
                ),
            ]
            raw = self.client.query_points(
                collection_name=self.dense_collection,
                prefetch=prefetch,
                query=_fusion_query(req, self.default_weights, self.rrf_k),
                limit=req.limit,
                query_filter=query_filter,
                search_params=search_params,
                with_payload=True,
            )
            hits = _to_hits(raw.points, req.strategy)
            return SearchResponse(
                hits=hits,
                strategy=req.strategy,
                latency_ms=(time.perf_counter() - started) * 1000,
                candidates_considered=len(raw.points),
                notes=notes + ["fused server-side in a single Query API request"],
            )

        # --- dense: one named vector field ---
        if req.strategy == "diverse":
            raw = self.client.query_points(
                collection_name=self.dense_collection,
                query=models.NearestQuery(
                    nearest=vector, mmr=models.Mmr(diversity=req.diversity)
                ),
                using=req.using,
                limit=req.limit,
                query_filter=query_filter,
                search_params=search_params,
                with_payload=True,
            )
        else:
            raw = self.client.query_points(
                collection_name=self.dense_collection,
                query=vector,
                using=req.using,
                limit=req.limit,
                query_filter=query_filter,
                search_params=search_params,
                with_payload=True,
            )

        return SearchResponse(
            hits=_to_hits(raw.points, req.strategy),
            strategy=req.strategy,
            latency_ms=(time.perf_counter() - started) * 1000,
            candidates_considered=len(raw.points),
            notes=notes,
        )

    def _similar(self, req: SearchRequest, started: float) -> SearchResponse:
        """Image-to-image search via the recommendation API.

        Seeded from an asset already in the index, so the query image never
        has to be embedded as a text surrogate.
        """
        if not req.asset_id:
            raise ValueError("similar strategy needs an asset_id seed")

        # The seed is given as the *asset_id* payload string, but the
        # recommendation API needs the numeric point id and its vector.
        # Look it up through the asset_id keyword index.
        seed = self.client.scroll(
            collection_name=self.dense_collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="asset_id", match=models.MatchValue(value=req.asset_id)
                    )
                ]
            ),
            limit=1,
            with_vectors=[req.using],
            with_payload=True,
        )[0]
        if not seed:
            raise ValueError(f"seed asset {req.asset_id} not found")

        point = seed[0]
        # `positive` accepts a point id directly, which is cheaper than
        # shipping the vector back. RecommendInput takes no `limit` — the
        # result count comes from the outer query's limit.
        raw = self.client.query_points(
            collection_name=self.dense_collection,
            query=models.RecommendQuery(
                recommend=models.RecommendInput(positive=[point.id])
            ),
            using=req.using,
            limit=req.limit + 1,  # over-fetch: the seed comes back too
            query_filter=_build_filter(req),
            with_payload=True,
        )
        # "More like this" should not return the source item itself.
        hits = [h for h in _to_hits(raw.points, req.strategy) if h.id != point.id][: req.limit]
        return SearchResponse(
            hits=hits,
            strategy=req.strategy,
            latency_ms=(time.perf_counter() - started) * 1000,
            candidates_considered=len(raw.points),
            notes=["recommendation API seeded from an indexed asset"],
        )

    def _rerank(
        self, req: SearchRequest, started: float, notes: list[str]
    ) -> SearchResponse:
        """Two-stage retrieval: dense/hybrid recall, then late interaction.

        Stage 1 produces a candidate pool; stage 2 rescores those candidates
        against the ColBERT multivector with MaxSim. The candidate pool must
        be much larger than the final limit — reranking only reorders what it
        is given.
        """
        if self.colbert is None:
            raise RuntimeError("rerank strategy needs a ColBERT encoder")

        # --- stage 1: candidate generation ---
        vector = self._query_vector(req)
        if vector is None:
            raise ValueError("rerank needs text or image")
        query_filter = _build_filter(req)

        candidates = self.client.query_points(
            collection_name=self.dense_collection,
            query=vector,
            using=req.using,
            limit=req.candidate_limit,
            query_filter=query_filter,
            with_payload=True,
        ).points

        if not candidates:
            return SearchResponse(
                hits=[], strategy=req.strategy, latency_ms=(time.perf_counter() - started) * 1000
            )

        # --- stage 2: late interaction over the candidate set ---
        query_multivector = self.colbert.embed_query(req.text or "")

        # Restrict the multivector search to the stage-1 candidates.
        candidate_filter = models.Filter(
            must=[models.HasIdCondition(has_id=[p.id for p in candidates])]
        )

        rescored = self.client.query_points(
            collection_name=self.rerank_collection,
            query=query_multivector.tolist(),
            using="colbert",
            limit=req.limit,
            query_filter=candidate_filter,
            with_payload=True,
        ).points

        # Map rescored ids back to the stage-1 payloads. The rerank collection
        # stores only `asset_id`, so the richer payload comes from stage 1.
        by_id = {p.id: p.payload for p in candidates}
        hits = []
        for p in rescored:
            merged = dict(by_id.get(p.id, {}))
            merged.update(p.payload or {})
            hits.append(
                SearchHit(
                    id=p.id,
                    score=p.score,
                    payload=merged,
                    asset_id=merged.get("asset_id"),
                    caption=merged.get("caption"),
                    strategy=req.strategy,
                )
            )

        notes.append(
            f"stage1 candidates={len(candidates)} -> stage2 rescored={len(rescored)} "
            f"(MaxSim late interaction)"
        )
        return SearchResponse(
            hits=hits,
            strategy=req.strategy,
            latency_ms=(time.perf_counter() - started) * 1000,
            candidates_considered=len(candidates),
            notes=notes,
        )

    def group_search(self, req: SearchRequest) -> SearchResponse:
        """Grouped retrieval — return the best chunk per parent document."""
        started = time.perf_counter()
        vector = self._query_vector(req)
        if vector is None:
            raise ValueError("group search needs text or image")

        raw = self.client.query_points_groups(
            collection_name=self.dense_collection,
            group_by=req.group_by or "asset_id",
            query=vector,
            using=req.using,
            limit=req.limit,
            group_size=1,
            query_filter=_build_filter(req),
            with_payload=True,
        )
        return SearchResponse(
            hits=_to_hits([g.hits[0] for g in raw.groups], "group"),
            strategy="group",
            latency_ms=(time.perf_counter() - started) * 1000,
            candidates_considered=len(raw.groups),
        )


def _to_hits(points: list[Any], strategy: str) -> list[SearchHit]:
    out = []
    for p in points:
        payload = p.payload or {}
        out.append(
            SearchHit(
                id=p.id,
                score=float(p.score),
                payload=payload,
                asset_id=payload.get("asset_id"),
                caption=payload.get("caption"),
                strategy=strategy,
            )
        )
    return out
