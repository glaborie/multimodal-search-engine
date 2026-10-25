"""Ingestion pipeline.

Loads a multimodal dataset, embeds it, and writes it into the two collections.

The dataset is Flickr8k: 8k images, each with 5 independent human-written
captions. That gives a free golden set — every caption is a ground-truth
reference to the image it describes — which is what makes the evaluation in
``evaluate.py`` a real measurement rather than a vibe check.

Images are read straight from the dataset's parquet shards with pyarrow.
The ``datasets`` streaming path is deliberately avoided: it aborts the
interpreter on this platform, and going direct also lets us pull exactly the
row groups we need instead of pulling the whole dataset.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)


@dataclass
class Asset:
    asset_id: str
    image: object  # PIL.Image
    caption: str
    alt_captions: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0
    source: str = ""
    tags: list[str] = field(default_factory=list)
    created_at: str = ""


def load_assets(
    dataset: str = "jxie/flickr8k",
    split: str = "test",
    limit: int = 2000,
) -> Iterator[Asset]:
    """Yield assets from a Hugging Face image-caption dataset.

    Each asset keeps *all* of its captions: the first is the indexed caption,
    the rest become additional golden-set queries for the same image.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    api = HfApi()
    info = api.dataset_info(dataset)
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"no parquet shards found for {dataset}")

    # Prefer the split's own shards when the naming makes that obvious.
    if split and split != "all":
        preferred = [s for s in shards if split in s]
        shards = preferred or shards

    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    emitted = 0

    for shard in shards:
        if emitted >= limit:
            break
        path = hf_hub_download(dataset, shard, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            if emitted >= limit:
                break
            tbl = pf.read_row_group(rg).to_pydict()
            for i in range(len(tbl["image"])):
                if emitted >= limit:
                    break
                raw = tbl["image"][i]
                image_bytes = raw["bytes"] if isinstance(raw, dict) else raw
                try:
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                except Exception as exc:  # pragma: no cover - corrupt row
                    log.warning("skipping undecodable image %d: %s", emitted, exc)
                    continue

                captions = [
                    tbl[f"caption_{j}"][i]
                    for j in range(5)
                    if f"caption_{j}" in tbl and tbl[f"caption_{j}"][i]
                ]
                if not captions:
                    continue

                yield Asset(
                    # Asset ids are used in API URLs, so they must be
                    # URL-safe: the dataset name and shard path both
                    # contain slashes, which break path parameters.
                    asset_id=_safe_asset_id(f"{dataset}:{shard}:{rg}:{i}"),
                    image=image,
                    caption=captions[0],
                    alt_captions=captions[1:],
                    width=image.width,
                    height=image.height,
                    source=dataset,
                    tags=["flickr"],
                    created_at=created,
                )
                emitted += 1


def _safe_asset_id(raw: str) -> str:
    """Make an asset id safe to use in a URL path.

    Slashes become ``~`` (not a legal URL path character), so the id stays
    a single path segment and survives routing intact.
    """
    return raw.replace("/", "~").replace(" ", "_")


def _parse_asset_id(asset_id: str) -> tuple[str, str, int, int]:
    """Undo :func:`_safe_asset_id` and return (dataset, shard, row_group, row)."""
    try:
        coords, row_group, row = asset_id.rsplit(":", 2)
        dataset, shard = coords.split(":", 1)
        return (
            dataset.replace("~", "/"),
            shard.replace("~", "/"),
            int(row_group),
            int(row),
        )
    except ValueError as exc:
        raise ValueError(
            f"not an asset id ('dataset:shard:row_group:row'): {asset_id!r}"
        ) from exc


def load_asset(asset_id: str) -> Asset:
    """Recover one asset (image and captions) from its id.

    The index stores only the coordinates of an asset, never its bytes -
    payloads would otherwise be a second copy of the dataset. Reading one
    row group back out of the cached parquet shard is enough to display it.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    dataset, shard, row_group, row = _parse_asset_id(asset_id)
    path = hf_hub_download(dataset, shard, repo_type="dataset")
    table = pq.ParquetFile(path).read_row_group(row_group).to_pydict()

    raw = table["image"][row]
    image_bytes = raw["bytes"] if isinstance(raw, dict) else raw
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    captions = [
        table[f"caption_{j}"][row]
        for j in range(5)
        if f"caption_{j}" in table and table[f"caption_{j}"][row]
    ]
    if not captions:
        raise ValueError(f"asset {asset_id!r} has no captions")

    return Asset(
        asset_id=asset_id,
        image=image,
        caption=captions[0],
        alt_captions=captions[1:],
        width=image.width,
        height=image.height,
        source=dataset,
        tags=["flickr"],
    )


def index_assets(
    client: QdrantClient,
    assets: list[Asset],
    encoder,
    *,
    dense_collection: str,
    rerank_collection: str | None = None,
    colbert=None,
    batch_size: int = 64,
) -> dict:
    """Embed and upload assets.

    The dense collection gets two named vectors per point (shared space and
    text-only space); the rerank collection gets one multivector per point.
    """
    stats = {"indexed": 0, "skipped": 0, "seconds": 0.0}
    started = time.perf_counter()

    for start in range(0, len(assets), batch_size):
        chunk = assets[start : start + batch_size]

        # The shared space needs the *image* tower for images and the *text*
        # tower for text; both land in the same space, so a text query can
        # match an image vector.
        img_vecs = encoder.encode_images([a.image for a in chunk])
        txt_vecs = encoder.encode_text([a.caption for a in chunk])

        points = [
            models.PointStruct(
                id=_point_id(a.asset_id),
                vector={
                    "siglip": img_vecs[i].tolist(),
                    "siglip_text": txt_vecs[i].tolist(),
                },
                payload={
                    "asset_id": a.asset_id,
                    "caption": a.caption,
                    "modality": "image",
                    "source": a.source,
                    "tags": a.tags,
                    "width": a.width,
                    "height": a.height,
                    "bytes": 0,
                    "created_at": a.created_at,
                },
            )
            for i, a in enumerate(chunk)
        ]
        client.upsert(collection_name=dense_collection, points=points, wait=True)
        stats["indexed"] += len(points)

        if rerank_collection and colbert is not None:
            mats = colbert.embed_documents([a.caption for a in chunk])
            rerank_points = [
                models.PointStruct(
                    id=_point_id(a.asset_id),
                    vector={"colbert": m.tolist()},
                    payload={"asset_id": a.asset_id},
                )
                for a, m in zip(chunk, mats, strict=True)
            ]
            client.upsert(collection_name=rerank_collection, points=rerank_points, wait=True)

        if start % (batch_size * 10) == 0:
            log.info("indexed %d/%d", stats["indexed"], len(assets))

    stats["seconds"] = time.perf_counter() - started
    log.info("indexed %d assets in %.1fs", stats["indexed"], stats["seconds"])
    return stats


def _point_id(asset_id: str) -> int:
    """Stable 64-bit unsigned point id derived from the asset id.

    The rerank collection must use the *same* id as the dense collection so
    the two can be joined on id during reranking. Qdrant point ids must be
    unsigned integers (or UUIDs), so the digest is masked into the unsigned
    range.
    """
    digest = hashlib.blake2b(asset_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False) & ((1 << 63) - 1)
