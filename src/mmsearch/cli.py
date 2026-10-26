"""Command-line interface.

    mmsearch setup                       create collections
    mmsearch index --limit 2000          ingest and embed a dataset
    mmsearch search "a dog on a beach"   query the index
    mmsearch eval --limit 200            measure retrieval quality
    mmsearch eval --dataset-name NAME    evaluate a stored golden dataset
    mmsearch dataset list|show|sync      manage the stored golden datasets
    mmsearch describe                    show collection schemas
    mmsearch show <asset-id>             save the image behind a search hit
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

from mmsearch import mlflow_tracking
from mmsearch.config import get_settings
from mmsearch.evaluate import (
    build_golden_set,
    eval_run_name,
    evaluate_strategy,
    golden_to_records,
    load_golden_dataset,
    log_to_mlflow,
    split_golden,
)
from mmsearch.ingest import index_assets, load_asset, load_assets
from mmsearch.schema import (
    describe,
    ensure_dense_collection,
    ensure_rerank_collection,
    make_client,
)
from mmsearch.strategies import SearchEngine, SearchRequest

log = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def _client():
    s = get_settings()
    return make_client(s.qdrant_url, s.qdrant_api_key, s.qdrant_prefer_grpc)


def cmd_setup(args) -> int:
    s = get_settings()
    client = _client()
    ensure_dense_collection(
        client,
        s.dense_collection,
        siglip_dim=s.siglip_dim,
        siglip_text_dim=s.siglip_dim,
        datatype=s.dense_datatype,
    )
    ensure_rerank_collection(
        client, s.rerank_collection, colbert_dim=s.colbert_dim, datatype=s.dense_datatype
    )
    print(json.dumps(describe(client, s.dense_collection), indent=2, default=str))
    print(json.dumps(describe(client, s.rerank_collection), indent=2, default=str))
    return 0


def cmd_index(args) -> int:
    from mmsearch.embeddings import ColBertEncoder, SiglipEncoder

    s = get_settings()
    client = _client()

    ensure_dense_collection(
        client,
        s.dense_collection,
        siglip_dim=s.siglip_dim,
        siglip_text_dim=s.siglip_dim,
        datatype=s.dense_datatype,
    )
    ensure_rerank_collection(
        client, s.rerank_collection, colbert_dim=s.colbert_dim, datatype=s.dense_datatype
    )

    log.info("loading up to %d assets from %s", args.limit, s.dataset)
    assets = list(load_assets(s.dataset, s.dataset_split, args.limit))
    log.info("loaded %d assets", len(assets))

    encoder = SiglipEncoder(s.siglip_model, s.device, s.dtype, s.siglip_batch_size)
    colbert = ColBertEncoder(s.colbert_model) if not args.no_rerank else None

    stats = index_assets(
        client,
        load_assets(s.dataset, s.dataset_split, args.limit),
        encoder,
        dense_collection=s.dense_collection,
        rerank_collection=s.rerank_collection if colbert else None,
        colbert=colbert,
        skip_existing=args.skip_existing,
        prune=args.prune,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _engine(with_colbert: bool = False):
    s = get_settings()
    client = _client()
    from mmsearch.embeddings import ColBertEncoder, SiglipEncoder

    encoder = SiglipEncoder(s.siglip_model, s.device, s.dtype, s.siglip_batch_size)
    colbert = ColBertEncoder(s.colbert_model) if with_colbert else None
    return SearchEngine(
        client,
        dense_collection=s.dense_collection,
        rerank_collection=s.rerank_collection,
        encoder=encoder,
        colbert=colbert,
        default_weights=s.rrf_weights,
        rrf_k=s.rrf_k,
    )


def cmd_search(args) -> int:
    engine = _engine(with_colbert=args.strategy == "rerank")
    req = SearchRequest(
        text=args.query,
        asset_id=args.asset_id,
        strategy=args.strategy,
        limit=args.limit,
        fusion=args.fusion,
        using=args.using,
    )
    resp = engine.search(req)
    print(f"strategy={resp.strategy} latency={resp.latency_ms:.1f}ms")
    for note in resp.notes:
        print(f"  note: {note}")
    for i, hit in enumerate(resp.hits, start=1):
        print(f"{i:>3}. [{hit.score:.4f}] {hit.asset_id}  {hit.caption}")
    return 0


def cmd_eval(args) -> int:
    engine = _engine(with_colbert=False)
    s = get_settings()

    if args.dataset_name:
        # Dataset-backed experiment: the stored dataset *is* the golden set.
        # Nothing is downloaded or decoded, and every run that names it is
        # measured on the same queries.
        golden = load_golden_dataset(args.dataset_name)
        split = args.dataset_name.rsplit("-", 1)[-1]
        if split not in {"tune", "holdout", "all"}:
            split = "all"
        dataset_name = args.dataset_name
        print(
            f"golden set: {len(golden)} queries from dataset "
            f"{args.dataset_name!r} (split={split})\n"
        )
    else:
        assets = list(load_assets(s.dataset, s.dataset_split, args.limit))
        golden = split_golden(
            build_golden_set(assets, captions_per_asset=args.captions), args.split
        )
        split = args.split
        print(
            f"golden set: {len(golden)} queries over {len(assets)} assets "
            f"(up to {args.captions} held-out captions each, split={split})\n"
        )

        # Record the golden set as an MLflow managed dataset so the Datasets
        # tab shows the queries each run was measured on, not just metrics.
        dataset_name = None
        if not args.no_mlflow:
            candidate = f"{s.dataset.split('/')[-1]}-golden-{split}"
            dataset = mlflow_tracking.ensure_golden_dataset(
                candidate, golden_to_records(golden)
            )
            if dataset:
                dataset_name = dataset["name"]
                print(
                    f"golden dataset: {dataset['name']} "
                    f"({dataset['records']} records, id {dataset['dataset_id']})\n"
                )

    strategies = args.strategies or ["dense", "hybrid"]
    results = []
    base_params = {
        "fusion": args.fusion,
        "rrf_k": s.rrf_k,
        "weights_lexical": args.weights[0] if args.weights else None,
        "weights_dense": args.weights[1] if args.weights else None,
        "using": args.using,
        "limit": args.limit,
        "split": split,
        "dataset": s.dataset,
        "dataset_split": s.dataset_split,
        "model": s.siglip_model,
        "collection": s.dense_collection,
        "captions_per_asset": None if args.dataset_name else args.captions,
    }
    # Bulk evaluation logs one run per strategy. ``tracing_disabled`` suppresses
    # the generic per-search trace (engine.search would emit one); the eval
    # loop writes its own per-query traces, associated with the run, so the
    # run's Evaluations tab has a row per query.
    with mlflow_tracking.tracing_disabled():
        for strategy in strategies:
            run_id = None
            if not args.no_mlflow:
                run_id = mlflow_tracking.start_eval_run(
                    eval_run_name(
                        strategy if args.fusion == "rrf" else f"{strategy}/{args.fusion}",
                        base_params,
                    ),
                    params=base_params,
                    tags={"golden_split": split, "kind": "eval"},
                    dataset=dataset_name,
                )
            res = evaluate_strategy(
                engine,
                golden,
                strategy=strategy,
                ks=s.eval_k,
                fusion=args.fusion,
                using=args.using,
                limit=args.limit,
                check_ann=args.check_ann,
                weights=args.weights,
                trace_run_id=None if (args.no_mlflow or args.no_trace) else run_id,
            )
            print(res.summary())
            results.append(res)

            if not args.no_mlflow:
                run_id = log_to_mlflow(
                    res,
                    params=base_params,
                    tags={"golden_split": split},
                    dataset=dataset_name,
                    run_id=run_id,
                )
                if run_id:
                    print(f"      -> mlflow run {run_id}")

    if len(results) > 1:
        best = max(results, key=lambda r: r.mrr_at_10)
        print(f"\nbest by MRR@10: {best.strategy}")
    return 0


def cmd_dataset_list(args) -> int:
    datasets = mlflow_tracking.list_golden_datasets()
    if not datasets:
        print("no golden datasets found (is MLflow reachable?)")
        return 0
    print(f"{'NAME':<30} {'RECORDS':>7}  {'DIGEST':<10}  ID")
    for dataset in datasets:
        print(
            f"{dataset['name']:<30} {dataset['records']:>7}  "
            f"{dataset['digest']:<10}  {dataset['dataset_id']}"
        )
    return 0


def cmd_dataset_show(args) -> int:
    records = mlflow_tracking.dataset_records(args.name)
    if records is None:
        print(f"dataset {args.name!r} not found", file=sys.stderr)
        return 1
    for i, record in enumerate(records[: args.limit], start=1):
        print(f"{i:>3}. {record.get('inputs', {}).get('query', '')}")
        print(f"     expectations: {record.get('expectations', {})}")
    print(f"\n{len(records)} records in {args.name!r}")
    return 0


def cmd_dataset_sync(args) -> int:
    """Materialise the golden sets as MLflow datasets, from the corpus.

    This is the only dataset command that touches Hugging Face: it builds the
    held-out queries once and writes the tune/hold-out halves, so later
    experiments can run without downloading or decoding images.
    """
    s = get_settings()
    assets = list(load_assets(s.dataset, s.dataset_split, args.limit))
    golden = build_golden_set(assets, captions_per_asset=args.captions)
    base = s.dataset.split("/")[-1]

    written = 0
    for split in ("tune", "holdout"):
        subset = split_golden(golden, split)
        info = mlflow_tracking.ensure_golden_dataset(
            f"{base}-golden-{split}", golden_to_records(subset)
        )
        if info:
            written += 1
            print(
                f"{info['name']:<30} {info['records']:>7} records  "
                f"id {info['dataset_id']}"
            )
        else:
            print(f"{base}-golden-{split}: not recorded (MLflow disabled or unreachable)")
    return 0 if written else 1


def cmd_show(args) -> int:
    asset = load_asset(args.asset_id)

    if args.out:
        out = Path(args.out)
    else:
        out = Path(tempfile.gettempdir()) / f"mmsearch-{_safe_filename(asset.asset_id)}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    asset.image.save(out, "JPEG", quality=90)

    print(f"{asset.asset_id}")
    print(f"  caption: {asset.caption}")
    for alt in asset.alt_captions:
        print(f"  alt:     {alt}")
    print(f"  size:    {asset.width}x{asset.height}")
    print(f"  image:   {out}")
    return 0


def _safe_filename(asset_id: str) -> str:
    """The id, reduced to something safe for a filesystem name."""
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in asset_id)[:120]


def cmd_describe(args) -> int:
    client = _client()
    s = get_settings()
    for name in (s.dense_collection, s.rerank_collection):
        if client.collection_exists(name):
            print(json.dumps(describe(client, name), indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mmsearch", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="do not log evaluation runs to MLflow",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="create collections").set_defaults(func=cmd_setup)

    p = sub.add_parser("index", help="ingest and embed a dataset")
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip assets already present in the dense collection (lazy, saves RAM)",
    )
    p.add_argument(
        "--prune",
        action="store_true",
        help="delete stale points whose asset_id is not in the indexed batch",
    )
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="query the index")
    p.add_argument("query", nargs="?", default=None)
    p.add_argument(
        "--asset-id",
        default=None,
        help="seed asset for the `similar` (image-to-image) strategy",
    )
    p.add_argument("--strategy", default="hybrid", choices=["dense", "hybrid", "rerank", "similar", "diverse"])
    p.add_argument(
        "--fusion",
        default="rrf_weighted",
        choices=["rrf", "dbsf", "rrf_weighted"],
        help="rrf = Qdrant's server default (equal weights); "
        "rrf_weighted = explicit Rrf(k, weights) using the tuned defaults; "
        "dbsf = distribution-based fusion",
    )
    p.add_argument("--using", default="siglip")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("eval", help="measure retrieval quality")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument(
        "--dataset-name",
        default=None,
        help="evaluate a golden set stored in MLflow instead of rebuilding it "
        "from the corpus (see `mmsearch dataset list`); ignores --limit, "
        "--captions and --split, which the dataset already fixes",
    )
    p.add_argument(
        "--captions",
        type=int,
        default=5,
        help="held-out golden queries per asset; the indexed caption is never "
        "used (Flickr8k supplies 4 held-out captions per image)",
    )
    p.add_argument("--strategies", nargs="*", default=None)
    p.add_argument(
        "--split",
        default="all",
        choices=["all", "tune", "holdout"],
        help="split the golden set by asset, so weights can be tuned on one half "
        "and validated on the other",
    )
    p.add_argument(
        "--fusion",
        default="rrf_weighted",
        choices=["rrf", "dbsf", "rrf_weighted"],
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs=2,
        default=None,
        metavar=("LEXICAL", "DENSE"),
        help="weighted-RRF weights for the two prefetches, in declaration order",
    )
    p.add_argument("--using", default="siglip")
    p.add_argument("--check-ann", action="store_true")
    p.add_argument(
        "--no-trace",
        action="store_true",
        help="do not trace individual queries; the run then has metrics but an "
        "empty Evaluations tab (one trace per query is written otherwise)",
    )
    # SUPPRESS so that omitting the flag here does not overwrite the
    # top-level --no-mlflow value with the subparser's default.
    p.add_argument("--no-mlflow", action="store_true", default=argparse.SUPPRESS)
    p.set_defaults(func=cmd_eval)

    sub.add_parser("describe", help="show collection schemas").set_defaults(func=cmd_describe)

    p = sub.add_parser("dataset", help="manage MLflow golden datasets")
    ds = p.add_subparsers(dest="dataset_command", required=True)
    ds.add_parser("list", help="list stored golden datasets").set_defaults(
        func=cmd_dataset_list
    )
    q = ds.add_parser("show", help="print records from a stored dataset")
    q.add_argument("name", help="dataset name, e.g. flickr8k-golden-holdout")
    q.add_argument("--limit", type=int, default=10)
    q.set_defaults(func=cmd_dataset_show)
    q = ds.add_parser("sync", help="build the tune/holdout datasets from the corpus")
    q.add_argument("--limit", type=int, default=300)
    q.add_argument("--captions", type=int, default=5)
    q.set_defaults(func=cmd_dataset_sync)

    p = sub.add_parser("show", help="save the image behind an asset id")
    p.add_argument("asset_id", help="an asset id from a search hit")
    p.add_argument("--out", default=None, help="path to write the JPEG to")
    p.set_defaults(func=cmd_show)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    # Configure tracking before any command runs. `configure` never raises:
    # if the tracking server is missing, commands still work.
    if not getattr(args, "no_mlflow", False):
        settings = get_settings()
        mlflow_tracking.configure(
            tracking_uri=settings.mlflow_tracking_uri,
            experiment=settings.mlflow_experiment,
            enabled=settings.mlflow_enabled,
        )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
