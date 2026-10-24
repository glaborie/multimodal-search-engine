"""Qdrant collection schema and index management.

The schema *is* the design. Everything a multimodal engine can do with Qdrant
reduces to which vector fields exist on a point, which of them are indexed,
and which payload fields carry filters.

API notes verified against qdrant-client 1.20.0 / Qdrant 1.20.0 server:

* ``create_payload_index`` takes the index parameters **as** ``field_schema``
  (the union includes ``TextIndexParams``); there is no ``field_params``
  argument.
* The text index uses ``stemmer=`` (a ``SnowballParams``), not ``stemming=``.
* ``Fusion`` is a plain enum, so the outer query of a hybrid search is
  ``FusionQuery(fusion=Fusion.RRF)`` or ``RrfQuery(rrf=Rrf(k=..., weights=...))``.
* BM25 over a payload field is served by ``TextQuery(text=...)`` with
  ``using=<payload field>``; the field's index must have ``scoring`` enabled.
"""

from __future__ import annotations

import logging
from typing import Literal

from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)

Datatype = Literal["float32", "float16", "turbo16", "turbo8", "turbo4"]

_DATATYPE_MAP = {
    "float32": models.Datatype.FLOAT32,
    "float16": models.Datatype.FLOAT16,
    "turbo16": models.Datatype.TURBO16,
    "turbo8": models.Datatype.TURBO8,
    "turbo4": models.Datatype.TURBO4,
}


def make_client(url: str, api_key: str | None = None, prefer_grpc: bool = False) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key, prefer_grpc=prefer_grpc, timeout=120)


def _caption_text_index() -> models.TextIndexParams:
    """Full-text index with BM25 scoring enabled.

    Qdrant 1.20 can score BM25 straight off a payload field, so the lexical
    leg of hybrid search needs no sparse vector and no backfill. That is a
    real difference from the classic "generate sparse vectors" approach:
    nothing is computed at index time and nothing needs recalculating when
    the captions change.
    """
    return models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        stemmer=models.SnowballParams(
            type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
        ),
        lowercase=True,
        stopwords=models.StopwordsSet(languages=[models.Language.ENGLISH]),
        min_token_len=2,
        max_token_len=20,
        scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
    )


def ensure_dense_collection(
    client: QdrantClient,
    collection: str,
    *,
    siglip_dim: int,
    siglip_text_dim: int,
    datatype: Datatype = "turbo16",
    hnsw_m: int = 16,
    hnsw_ef_construct: int = 100,
    on_disk_payload: bool = False,
) -> None:
    """Create the multi-representation dense collection.

    Two named vector fields:

    * ``siglip``      — shared text+image space. Cross-modal queries use this.
    * ``siglip_text`` — text tower only. Stronger on long natural-language
      queries than the shared tower, which is trained mainly for short
      caption-style matching.

    Both are indexed with HNSW because both are first-stage retrievers.
    """
    if client.collection_exists(collection):
        log.info("collection %s already exists", collection)
        return

    dt = _DATATYPE_MAP[datatype]
    client.create_collection(
        collection_name=collection,
        vectors_config={
            "siglip": models.VectorParams(
                size=siglip_dim,
                distance=models.Distance.COSINE,
                datatype=dt,
                hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=hnsw_ef_construct),
            ),
            "siglip_text": models.VectorParams(
                size=siglip_text_dim,
                distance=models.Distance.COSINE,
                datatype=dt,
                hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=hnsw_ef_construct),
            ),
        },
        on_disk_payload=on_disk_payload,
    )

    # BM25-scored full-text index on the caption.
    client.create_payload_index(
        collection_name=collection,
        field_name="caption",
        field_schema=_caption_text_index(),
    )

    for field, schema in (
        ("asset_id", models.PayloadSchemaType.KEYWORD),
        ("modality", models.PayloadSchemaType.KEYWORD),
        ("source", models.PayloadSchemaType.KEYWORD),
        ("tags", models.PayloadSchemaType.KEYWORD),
        ("width", models.PayloadSchemaType.INTEGER),
        ("height", models.PayloadSchemaType.INTEGER),
        ("bytes", models.PayloadSchemaType.INTEGER),
        ("created_at", models.PayloadSchemaType.DATETIME),
    ):
        client.create_payload_index(
            collection_name=collection, field_name=field, field_schema=schema
        )

    log.info("created dense collection %s", collection)


def ensure_rerank_collection(
    client: QdrantClient,
    collection: str,
    *,
    colbert_dim: int,
    datatype: Datatype = "turbo16",
) -> None:
    """Create the late-interaction (multivector) collection.

    Two deliberate choices:

    * **HNSW disabled** (``m=0``). The graph is never used for multivectors —
      a per-token index over every point is expensive to build and is not what
      this field is for. It is a *scoring* structure, not an ANN structure.
    * **Separate collection** from the dense one. Co-locating large
      multivectors with dense vectors degrades dense-only queries too, because
      every point read drags the multivector payload along with it.
    """
    if client.collection_exists(collection):
        log.info("collection %s already exists", collection)
        return

    client.create_collection(
        collection_name=collection,
        vectors_config={
            "colbert": models.VectorParams(
                size=colbert_dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                datatype=_DATATYPE_MAP[datatype],
                hnsw_config=models.HnswConfigDiff(m=0),
            )
        },
    )

    client.create_payload_index(
        collection_name=collection,
        field_name="asset_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    log.info("created rerank collection %s", collection)


def enable_quantization(client: QdrantClient, collection: str, *, bits: str = "bits8") -> None:
    """Add a quantized copy alongside the original vectors.

    Quantization is *not* a datatype: the originals are kept and a compressed
    copy is added for the ANN pass, then candidates are rescored against the
    originals. The 1.20 benchmarks showed the 8-bit TurboQuant encoding
    out-recalled scalar quantization on 10 of 11 datasets, so it is the
    default here.

    Any binary quantization requires rescoring, and oversampling 3-5x minimum,
    or recall loss is severe.
    """
    client.update_collection(
        collection_name=collection,
        quantization_config=models.TurboQuantization(
            turbo=models.TurboQuantQuantizationConfig(bits=bits)
        ),
    )
    log.info("enabled %s quantization on %s", bits, collection)


def describe(client: QdrantClient, collection: str) -> dict:
    """Human-readable summary of a collection's schema."""
    info = client.get_collection(collection)
    vectors = {}
    for name, params in (info.config.params.vectors or {}).items():
        vectors[name] = {
            "size": params.size,
            "distance": str(params.distance),
            "datatype": str(params.datatype),
            "multivector": params.multivector_config is not None,
            "hnsw_m": getattr(params.hnsw_config, "m", None),
        }
    return {
        "name": collection,
        "status": str(info.status),
        "points": info.points_count,
        "indexed_vectors": info.indexed_vectors_count,
        "vectors": vectors,
        "quantization": str(info.config.quantization_config),
    }
