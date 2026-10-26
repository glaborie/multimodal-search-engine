# Technical improvements

Ordered by evidence-per-hour. Every claim below was measured on this checkout
(1,000-asset Flickr8k index, CPU), not copied from generic advice.

---

## 1. The eval is leaking its own indexed text (fix first)

`build_golden_set` used `asset.caption` as the query — and `asset.caption` is
`caption_0`, the exact string stored in the `caption` payload and BM25-indexed.
The lexical leg of `hybrid` was therefore matching the answer verbatim.

Same 150 queries, both ways:

| golden query source | strategy | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| `caption_0` (current) | hybrid | **0.867** | 1.000 | 1.000 | 0.926 |
| held-out `caption_1` | hybrid | **0.733** | 0.927 | 0.967 | 0.818 |
| `caption_0` | dense | 0.720 | 0.947 | 0.973 | 0.816 |
| held-out `caption_1` | dense | 0.707 | 0.933 | 0.973 | 0.807 |

Hybrid's advantage is roughly halved when the query is not the indexed string,
and R@10 falls off the ceiling.

- [x] Build the golden set from `alt_captions` only; keep `caption_0` strictly
  as the indexed field. Skip assets with no alt captions.
- [x] Update `tests/test_golden.py` (queries are no longer `caption_0`) and add
  a test asserting `asset.caption` never appears as a query.
- [x] Re-run `make tune` / `make validate`; the shipped `rrf_weights` were
  tuned against the leaky set, so they were suspect too.
- [x] Add bootstrap confidence intervals to `evaluate_strategy`. At 150 queries
  a 1–2 point gap is noise, and `tune` sweeps seven weight pairs — picking the
  max without an interval is overfitting.

**Effort: S. Done.**

Result on the corrected set (300 images × 4 held-out captions = 1200 queries,
600 per half):

| weights | tune R@1 [95% CI] | holdout R@1 |
|---|---|---|
| 0.1 / 0.9 | 0.730 [0.695, 0.765] | **0.695** [0.657, 0.732] |
| 0.2 / 0.8 | 0.723 [0.688, 0.760] | — |
| 0.3 / 0.7 (old default) | 0.723 [0.688, 0.757] | 0.685 [0.647, 0.722] |
| 0.5 / 0.5 | 0.588 [0.550, 0.627] | — |
| `dense` alone | 0.730 [0.695, 0.765] | 0.695 [0.657, 0.732] |

Two findings:

1. **Hybrid's edge was the leak.** On held-out captions hybrid and dense now
   tie exactly (R@1 0.695 both, overlapping CIs). The previously reported
   +1.7 R@1 was `caption_0` being used as a query. Default weights moved to
   `0.1 / 0.9`; 0.1–0.3 are statistically indistinguishable.
2. **`split_golden` had a parity bug.** With an even number of captions per
   asset, `order % 2` over queries put every asset in `holdout` (`tune` came
   back with 0 queries). Buckets are now assigned per asset, and a test
   asserts both halves are non-empty.

---

## 1b. Datasets as the unit of experimentation (done)

An eval run carried only aggregate metrics, so "which queries produced this
number?" meant re-running and hoping the corpus had not changed. The golden set
is now materialised as an MLflow managed evaluation dataset —
`flickr8k-golden-tune` and `flickr8k-golden-holdout`, 600 records each — using
the `inputs`/`expectations` schema, and every run is linked to the dataset it
was measured on.

- [x] `mlflow_tracking.ensure_golden_dataset` / `list_golden_datasets` /
  `dataset_records`; idempotent merge, no re-upload when the record count is
  unchanged.
- [x] `mmsearch dataset list|show|sync` and `eval --dataset-name NAME`.
- [x] `make datasets`, `dataset-show`, `dataset-sync`, `eval-dataset`,
  `tune-dataset`, `experiment`.
- [x] Verified `make experiment` reproduces the corpus-path numbers from the
  stored sets (tune R@1 0.730 at 0.1/0.9, holdout 0.695) without downloading
  or decoding an image.

**Effort invested: M.** `dataset sync` is the only dataset command that touches
Hugging Face; everything else reads the stored records.

---

## 2. Traces contain no search data

A real trace's `search` span has only MLflow's own keys — no strategy, latency,
hit count:

```
span: search | type: RETRIEVER
attributes: {'mlflow.traceRequestId': ..., 'mlflow.spanType': 'RETRIEVER', ...}
```

`set_span_attributes()` grabs `get_current_context().span`, which does not
exist in 3.17.2, so it silently no-ops. The working API is
`mlflow.get_current_active_span()`, which does expose
`set_attribute`/`set_attributes` (verified).

- [x] Fix `set_span_attributes` to use `mlflow.get_current_active_span()`.
- [x] Evaluation runs trace one span per query (`mlflow_tracking.trace_query`),
  associated with the run via `start_span(run_id=...)`, with per-query
  assessments, so the run's Evaluations tab is populated. Opt out with
  `--no-trace`.
- [x] Add child spans for the lexical leg, the dense leg, and the rerank stage;
  put the query text and hit ids on them. Hybrid's lexical and dense legs are
  prefetches of *one* server-side request, so they are described on a single
  `hybrid` span (`search.legs`, both leg configs, fused hit ids): re-fusing the
  legs client-side to time them separately changed the ranking on 7–11 of 12
  measured queries. `rerank` is split for real — `dense` (stage 1 pool) then
  `rerank` (MaxSim rescore) — and every strategy gets an `embed` span.
- [x] `_last_active_trace_id` is never assigned, so
  `get_last_active_trace_id()` always falls back to a search.
- [x] `configure()` caches a failed probe forever — MLflow being down at boot
  turns tracing off until restart. (Retry window: 30 s.)

**Effort: S. Done.**

---

## 3. Reproducibility is currently accidental

- [x] `mmsearch-api` is **6.8 GB** and ships `torch 2.14.1+cu130` with
  `torch.cuda.is_available() == False`. Install from
  `https://download.pytorch.org/whl/cpu` (build arg for the GPU case).
- [x] Requirements are open-ended (`torch>=2.11`, `transformers>=4.57`, …).
  A `uv lock` (or pip-compile) makes builds deterministic and faster.
- [x] `make venv` uses `uv venv --system-site-packages` + `--no-deps`, so
  `.venv` silently borrows `fastapi`/`uvicorn` from `~/.local` — the same user
  site that had the stale MLflow and the broken `openai`/`distro` pair that
  forces `pytest -p no:deepeval`. Use a real isolated venv with an explicit
  CUDA torch index.
- [x] The MLflow container `pip install`s `psycopg`/`boto3` on every start;
  bake a small pinned image.

**Effort: M.**

---

## 4. Indexing holds the dataset in RAM and redoes work

- [x] `cmd_index` does `assets = list(load_assets(...))` — every decoded PIL
  image is resident before a single vector is computed (~0.5 GB per 1k images,
  ~4 GB for the full 8k). Make `index_assets` consume an iterator.
- [x] No incremental path: a second `index --limit 2000` re-embeds everything.
  Scroll existing point ids, skip them, add `--prune` for stale points.

**Effort: S–M. Done.** (commit 5fe4132)

---

## 5. Image serving is one parquet open per tile

`/assets/{id}/image` costs ~0.28 s warm; a 60-tile grid fires 60 independent
`hf_hub_download` + row-group reads.

- [ ] `lru_cache` resolved shard paths and pass `local_files_only=True` after
  first resolution so a request cannot block on the Hub.
- [ ] Add `?w=320` and an on-disk thumbnail cache keyed by `(asset_id, w)`.
- [ ] Keep one open `ParquetFile` per shard instead of reopening per request.

**Effort: S.**

---

## 6. Smaller correctness/API issues

- [ ] `candidates_considered` is misleading: for dense and hybrid it is
  `len(raw.points)` (the returned count, ≤ limit), not the candidate pool. A
  trace recorded `0` for a dense search with 3 requested.
- [ ] HTTP and CLI disagree on fusion: `POST /search/text` defaults to `rrf`,
  the CLI/UI to `rrf_weighted`. Same query, different ordering.
- [ ] `rerank` + image query is broken-ish: stage 2 embeds `req.text or ""`.
  Fall back to `dense` with a note, or rerank on the candidate captions.
- [ ] `rerank` stage 1 is dense-only. Feed it the hybrid candidate pool to
  combine lexical recall with late-interaction precision.
- [ ] `siglip_text` is populated on every point and nothing queries it. Either
  wire text→text caption search to it or drop the field.
- [ ] `diversity` is not in `SearchBody`, so the one strategy that needs a knob
  cannot be tuned over HTTP.
- [ ] Dead payload field `"bytes": 0`.

**Effort: S each.**

---

## 7. Exposure and operations

- [ ] The API, UI, and image route bind `0.0.0.0` with no auth. One `curl` loop
  against `/assets/{id}/image` is a CPU/disk DoS, and `/ui` is an open query
  endpoint. Default to `127.0.0.1:8110:8100` in compose, or add a shared token.

**Effort: S.**

---

## 8. Tests and CI

43 tests exist; none cover the areas that broke:

- [ ] A test asserting `configure()` activates the right experiment.
- [ ] Coverage for `load_asset` / `_parse_asset_id`.
- [ ] Fake-client tests for fusion construction and the rerank stage.
- [ ] A CI job (`ruff` + `pytest`) and a compose smoke test hitting
  `/mlflow/status` and `/ui`. The missing `mlflow` package in the image and the
  403 host-header rejection would both have been caught.

**Effort: S–M.**
