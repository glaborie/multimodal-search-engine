# Multimodal Search Engine

Retrieval that treats embeddings as a **multi-modal, multi-representation
index** — not a single vector space holding text for a chatbot to quote.

Built on Qdrant 1.20 with SigLIP2 (cross-modal) and ColBERT (late
interaction), and measured against a golden set rather than assumed.

---

## What this does that RAG does not

Classic RAG collapses every document into one text embedding in one vector
field. That design discards most of what embeddings can do. This engine is
built around five capabilities a text-only RAG index cannot express:

| Capability | Qdrant mechanism | Strategy |
|---|---|---|
| **Cross-modal** — text query matches images, image query matches text | named vectors in a shared space | `dense` |
| **Lexical fusion** — BM25 scored straight off the payload, no sparse vector | `TextQuery` + BM25 scoring on a text index | `hybrid` |
| **Late interaction** — token-level matching, not one pooled vector | multivectors + `MAX_SIM` | `rerank` |
| **Diversity control** — kill near-duplicates | `Mmr(diversity=...)` | `diverse` |
| **Image-to-image** — "more like this" | recommendation API | `similar` |

---

## Quick start

```bash
cd /home/glaborie/multimodal-search-engine
docker compose up -d          # Qdrant 1.20 on localhost:6340
source .venv/bin/activate

mmsearch setup                # create the collections
mmsearch index --limit 1000   # embed + upload the dataset
mmsearch search "two brown dogs playing in the snow" --strategy hybrid
mmsearch eval --limit 300 --captions 5 --strategies dense hybrid --check-ann
```

---

## Architecture

Two collections, deliberately split:

```
mm_assets   ── named vectors
               siglip        768d  Cosine  turbo16   shared text+image space
               siglip_text   768d  Cosine  turbo16   text tower only
             ── payload indexes
               caption       TEXT + BM25 scoring     <- no sparse vector needed
               asset_id / modality / source / tags / width / height / created_at

mm_rerank   ── named vectors
               colbert        96d  Cosine  turbo16  multivector, MAX_SIM, hnsw m=0
```

### Why two collections

> *"Co-locating large multi-vectors (especially ColBERT) with dense vectors
> degrades ALL queries, even those only using dense. At millions of points,
> users report 13s latency dropping to 2s after removing ColBERT."*
> — Qdrant model-migration skill

Multivectors used for reranking also need `hnsw_config=m=0`: the graph is
never used for MaxSim scoring, so building one is pure cost.

Splitting means dense queries never touch multivector storage, and the rerank
index is disposable derived data — rebuildable from `mm_assets`.

**The honest trade-off:** fusion across two collections cannot happen inside a
single Query API call, so reranking costs a second round trip. At this scale
that is the right trade. The alternative is paying the storage tax on every
dense query forever.

### Why turbo16, not float16

The Qdrant 1.20 release notes name CLIP and Cohere explicitly as models where
`float16` rounds poorly — a few large coordinates dominate the embedding and
lose disproportionate precision. `turbo16` applies the TurboQuant rotation
first, so it matches `float32` recall at half the size. SigLIP is a
CLIP-family model, so `float16` would be a quiet quality regression here.

---

## Measured results

Flickr8k test split, 300 images × 5 independent human captions. One caption per
image is indexed as the payload text; the other **four are held out** and used
only as queries, so no query string ever appears in the index. 1200 queries in
total, 600 per half.

Weights are tuned on one half of the golden set and validated on the other,
**split by asset** so an image's captions never straddle the split.

**Methodology note.** Earlier versions of this README reported hybrid beating
dense, first by +15 Recall@1 and then by +1.7. Both numbers were wrong, and
both came from the same leak: a query that is also the indexed caption lets
BM25 match the answer verbatim. Three successive golden-set defects kept
re-introducing it:

| Golden set | queries/half | per asset | dense R@1 | hybrid R@1 | Apparent result |
|---|---|---|---|---|---|
| only `caption_0` (the indexed text) | — | 1.0 | 0.830 | 0.980 | hybrid +15 |
| split bug kept only `caption_0` | 150 | 0.5 | 0.720 | 0.853 | hybrid +12 |
| 5 captions, including `caption_0` | 750 | 2.5 | 0.727 | 0.744 | hybrid +1.7 |
| **held-out captions only (current)** | **600** | **2.0** | **0.695** | **0.695** | **no gain** |

The second row is the split bug. It dropped captions 2..M of every asset, so
asset isolation held — but the only surviving captions were the ones *indexed
into the payload*, so the self-match leak returned through the back door while
the split still looked correct. The tell is the **queries-per-asset ratio**:
150 queries over 300 assets is 0.5 captions per image, which is impossible for
a set built from five captions each.

The third row is subtler and survived longer. Using all five captions still
included `caption_0`, so one query in five was the exact indexed string. That
was enough to keep a small, entirely fake hybrid edge. The fix is therefore
structural rather than arithmetic: `build_golden_set` reads `alt_captions`
only, and a test asserts `asset.caption` never becomes a query.

Fixing that exposed one more bug worth naming. `split_golden` assigned buckets
with `order % 2` over *queries*; with four held-out captions per asset, every
asset's first query lands on an odd index, so the whole set went to `holdout`
and `tune` came back empty (`0q` in the sweep). Buckets are now assigned per
asset, and the suite asserts both halves are non-empty.

### Fusion weight sweep (tune half, 600 queries)

Weights are `(lexical, dense)` in prefetch declaration order, at `k=2`.
The reference rows are the three fusion modes you can actually run:

| Configuration | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| `dense` only — no fusion | 0.730 | 0.928 | 0.962 | 0.816 | 0.850 |
| Qdrant's server-default RRF (equal weights, server's own `k`) | 0.588 | 0.913 | 0.958 | 0.732 | 0.786 |
| explicit `k=2`, weights `0.5 / 0.5` | 0.588 | 0.912 | 0.958 | 0.732 | 0.786 |
| DBSF (no parameters) | 0.578 | 0.830 | 0.902 | 0.691 | 0.738 |

Then the sweep over weights at `k=2` (95% bootstrap CI on R@1):

| weights | R@1 [95% CI] | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| **0.1 / 0.9** | **0.730** [0.695, 0.765] | 0.928 | 0.967 | 0.817 | 0.852 |
| 0.2 / 0.8 | 0.723 [0.688, 0.760] | 0.922 | 0.965 | 0.813 | 0.849 |
| 0.3 / 0.7 | 0.723 [0.688, 0.757] | 0.927 | 0.962 | 0.808 | 0.844 |
| 0.4 / 0.6 | 0.693 [0.655, 0.727] | 0.918 | 0.962 | 0.788 | 0.829 |
| 0.5 / 0.5 | 0.588 [0.550, 0.627] | 0.912 | 0.958 | 0.732 | 0.786 |
| 0.7 / 0.3 | 0.400 [0.360, 0.440] | 0.868 | 0.947 | 0.593 | 0.678 |
| 0.9 / 0.1 | 0.332 [0.295, 0.368] | 0.613 | 0.885 | 0.474 | 0.564 |
| 0.0 / 1.0 (dense only) | 0.730 [0.695, 0.765] | 0.928 | 0.962 | 0.816 | 0.850 |

Three things to read off this table:

1. **The `0.0 / 1.0` row reproduces the dense baseline exactly** (0.730 / 0.816
   / 0.850). That is the sanity check on the weighting implementation: zeroing
   the lexical leg must give back pure dense search.
2. **Weights 0.1–0.3 are statistically indistinguishable** — their R@1 CIs
   overlap almost completely. 0.1/0.9 is the nominal maximum, but the sweep
   cannot resolve it from 0.2 or 0.3; the choice is a defensible default, not
   a measured win. From 0.4 upward the loss is real, and equal weights are
   worse than dense alone (0.588 vs 0.730).
3. **Qdrant's default equal weights underperform dense**, and DBSF is worse
   still (0.578, with a much weaker R@5 of 0.830). The BM25 leg fires on
   common words like *"dog"* and *"snow"* and drags the semantic ranking down.
   This is precisely why weights are swept on labels instead of shipped as
   defaults.

The chosen default is therefore **0.1 / 0.9** (`MM_RRF_WEIGHTS`) — the sweep
maximum, and the least lexical influence that still qualifies as hybrid.
On this dataset the lexical contribution is at best neutral; see below.

### The three fusion modes are genuinely different

`--fusion` selects the mechanism, and the names say exactly what each does:

| Flag | What it builds | Result |
|---|---|---|
| `--fusion rrf` | `FusionQuery(fusion=Fusion.RRF)` — Qdrant's server default | R@1 0.588 |
| `--fusion rrf_weighted` | `RrfQuery(rrf=Rrf(k, weights))` — explicit weights | R@1 0.730 |
| `--fusion dbsf` | `FusionQuery(fusion=Fusion.DBSF)` | R@1 0.578 |

`rrf_weighted` is the default everywhere — CLI and API — so the tuned weights
apply unless you explicitly ask for Qdrant's own. The default is the tuned
configuration, not a synonym for it; `--fusion rrf` is how you reproduce the
server default for comparison.

### Held-out validation (600 queries, never used for tuning)

The golden set is split **by asset** into a `tune` half and a `holdout` half,
so an image's four held-out captions never straddle the split. The weights
above were chosen on the tune half; the holdout numbers are the ones that
count.

| Strategy | Split | R@1 [95% CI] | R@5 | R@10 | MRR@10 | nDCG@10 | Latency |
|---|---|---|---|---|---|---|---|
| `dense` | tune | 0.730 [0.695, 0.765] | 0.928 | 0.962 | 0.816 | 0.850 | 16.1ms |
| `hybrid` (0.1/0.9) | tune | 0.730 [0.695, 0.765] | 0.928 | 0.967 | 0.817 | 0.852 | 15.4ms |
| `dense` | **holdout** | **0.695** [0.657, 0.732] | 0.910 | 0.962 | 0.789 | 0.829 | 16.1ms |
| `hybrid` (0.1/0.9) | **holdout** | **0.695** [0.657, 0.732] | 0.912 | 0.962 | 0.791 | 0.831 | 14.8ms |

**On the corrected golden set, hybrid no longer beats dense.** R@1 is
identical on both halves, and the remaining holdout differences are +0.2pt
R@5, +0.2pt MRR@10 and +0.2pt nDCG@10 — far inside the confidence intervals.
The +1.7 R@1 previously reported was the indexed-caption leak, not fusion.

Hybrid with Qdrant's default equal weights scored R@1 0.588 on the tune half,
i.e. **well below dense alone** (0.730). Fusion is not automatically an
improvement; the weights are the whole story, and here the honest story is
that the lexical leg is neutral at best.

What would change that: queries whose answer depends on exact wording the
caption carries and the embedding does not — `"no parking"`, names, numbers.
Flickr8k captions are short and generic, so a held-out caption shares almost
all of its vocabulary with the indexed one; that is the regime where BM25
gains least.

### Tracking runs, traces and datasets in MLflow

`make eval`, `make tune` and `make validate` log to the MLflow stack on
:5001. Three things show up there:

- **Runs** — one per (strategy, split, weights), with R@k, MRR, nDCG, latency
  and the bootstrap CI bounds as metrics, and the configuration as params.
- **Traces** — one span per live search request from the API or CLI, so a bad
  result can be opened and inspected rather than guessed at.
- **Datasets** — the golden set itself, recorded as an MLflow managed
  evaluation dataset: `flickr8k-golden-tune` and `flickr8k-golden-holdout`,
  600 queries each. Every run is linked to the dataset it was measured on, so
  the Datasets tab answers *"which queries produced this number?"* — not just
  *"what was the number?"*.

Dataset records use MLflow's evaluation schema: `inputs.query` is the
held-out caption and `expectations.relevant_asset_ids` is the correct image.
Re-running an evaluation merges into the existing dataset instead of creating
a new one, so a seven-config weight sweep uploads the 600 records once.

**Per-query traces fill the run's Evaluations tab.** The run is created before
the queries run, and each query is traced as a `RETRIEVER` span stamped with
that run id (`mlflow.sourceRun`). Its retrieved asset ids are the span output,
and `hit_at_1`, `reciprocal_rank` and `ndcg_at_10` are logged as assessments on
the span. That is what the Evaluations tab reads: a run whose metrics exist but
whose queries were never traced has an empty tab, with nothing per-query to
show. Runs created before this wiring (`d1c4e09d…`, `24863bf1…`) are in that
state and stay that way — re-run the evaluation to get a run with traces.

Each trace costs one write, so `--no-trace` turns per-query tracing off when
only the aggregate metrics matter:

```bash
.venv/bin/python -m mmsearch.cli eval --dataset-name flickr8k-golden-holdout --no-trace
```

`make dataset-sync` materialises the tune and holdout datasets once, from the
corpus. `make experiment` then sweeps weights and validates against the
stored records — no Hugging Face download and no image decode, so the
experiment is reproducible and starts in seconds.

```
http://localhost:5001/#/experiments/1/datasets
```

**Reading them from the CLI.** A bare `mlflow` command uses MLflow's default
local store — `sqlite:///mlflow.db` in the current directory — not the server on
:5001. That file exists in this checkout, so
`mlflow datasets list --experiment-id 1` prints an empty table (no error) while
the two datasets sit on the server. Point the CLI at the same store:

```bash
make mlflow-datasets                                  # wrapped, does it for you
MLFLOW_TRACKING_URI=http://localhost:5001 mlflow datasets list --experiment-id 1
```

Two datasets is expected, not duplication: `flickr8k-golden-tune` is the half
the weights are swept on, `flickr8k-golden-holdout` the half they are validated
on. A run is linked to the one it was scored against, which is why the tune
runs and the validation runs show different datasets.

### The diagnostic order

Quality issues are attributed to the right layer, cheapest check first:

1. **Exact search** — if exact is bad, the model or data is at fault, not Qdrant.
2. **Approximate vs exact** — isolates HNSW tuning from everything else.
3. **Strategy comparison** — confirms fusion actually beats each leg alone.

`mmsearch eval --check-ann` reports the ANN-vs-exact overlap so a regression
can be traced to the index rather than guessed at. On this corpus the overlap
is **1.000 for dense** — the index is not the limiting factor, which is why
the fix was fusion weighting rather than HNSW tuning.

Reproduce with:

```bash
make tune       # sweep weights on the tune half
make validate   # score the tuned weights on the held-out half
```

---

## Strategies in detail

### `hybrid` — one round trip

Qdrant 1.20's `TextQuery` scores BM25 directly off the full-text payload
index, so lexical and semantic evidence fuse **server-side in a single
request**:

```python
query_points(
    prefetch=[
        Prefetch(query=TextQuery(text=...), using="caption", limit=100),
        Prefetch(query=vector,              using="siglip",  limit=100),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=10,
)
```

No sparse vectors, no backfill, no `avg_len` calibration.

> **Ordering constraint:** `$score[i]` indexes prefetches in *declaration
> order*. Reordering the `prefetch` list silently shifts which weight applies
> to which retriever.

### `rerank` — two stages

Stage 1 generates a candidate pool (dense or hybrid). Stage 2 rescores those
candidates against the ColBERT multivector with MaxSim, restricted to the
candidate ids via `HasIdCondition`.

Candidate depth matters: `candidate_limit` must be well above the final
`limit`, or reranking has nothing to reorder. Default is 100 → 10.

### `similar` — image-to-image

Seeded from an asset already in the index via the recommendation API, so the
query image never has to be embedded as a text surrogate.

---

## API

```bash
uvicorn mmsearch.api:app --host 0.0.0.0 --port 8110
```

| Endpoint | Purpose |
|---|---|
| `POST /search/text` | text query — `dense`/`hybrid`/`rerank`/`diverse` |
| `POST /search/image` | image query (base64) — same strategies, cross-modal |
| `POST /search/similar` | image-to-image from an indexed asset |
| `GET /assets/similar?asset_id=...` | image-to-image, GET form |
| `GET /assets/{id}/image` | the source image behind a search hit |
| `GET /ui` | browser search UI, results as an image grid |
| `GET /schema` | collection layout |
| `GET /health` | liveness + Qdrant version |

**Why `similar` takes a query parameter.** Asset ids are made URL-safe at
ingest time (slashes become `~`), so path segments work — see
`GET /assets/{id}/image`. The `similar` GET form keeps `asset_id` in the
query string for symmetry with the POST body form, which needs no escaping
at all.

---

## Configuration

Every setting is an environment variable with a local default (`MM_` prefix):

| Variable | Default | Notes |
|---|---|---|
| `MM_QDRANT_URL` | `http://localhost:6340` | |
| `MM_SIGLIP_MODEL` | `google/siglip2-base-patch16-256` | 768d, Apache-2.0, multilingual |
| `MM_COLBERT_MODEL` | `answerdotai/answerai-colbert-small-v1` | 96d late interaction |
| `MM_DENSE_DATATYPE` | `turbo16` | `float32`/`float16`/`turbo16`/`turbo8`/`turbo4` |
| `MM_DEVICE` | `auto` | falls back to CPU with fp32 |
| `MM_RRF_K` | `2` | Qdrant default; tune on labels before weights |
| `MM_RRF_WEIGHTS` | `[0.1, 0.9]` | weighted-RRF weights, `(lexical, dense)` |
| `MM_RERANK_CANDIDATE_LIMIT` | `100` | must exceed the final limit |

---

## Makefile

`make help` lists every target. The common ones:

```bash
make test              # unit tests — no external services
make test-integration  # against a live Qdrant
make test-all          # both

make venv              # isolated venv from uv.lock (CPU torch)
make venv-gpu          # swap to CUDA torch build
make install           # install runtime deps (alias for venv)
make lock              # re-resolve and rewrite uv.lock
make lock-check        # fail if uv.lock is out of date

make ingest            # embed + index      (LIMIT=1000)
make ingest-skip       # incremental index, skip existing points
make ingest-prune      # incremental index, delete stale points
make reindex           # drop + recreate collections, then ingest
make reset             # delete both collections

make api               # start the API      (PORT=8110)
make api-bg            # background + api-stop / api-health / api-smoke
make check-port        # fail fast if API port is bound

make search            # query              (QUERY="..." STRATEGY=hybrid)
make similar           # image-to-image     (ASSET_ID=...)
make rerank            # late interaction
make describe          # collection schemas

make eval              # measure quality
make tune              # sweep fusion weights on the tune split
make validate          # score on the held-out split

make dataset-sync      # build the tune/holdout golden datasets once
make datasets          # list stored MLflow datasets
make mlflow-datasets   # same, through the mlflow CLI on the right server
make dataset-show      # print records (DATASET_NAME=... LIMIT=10)
make eval-dataset      # score one stored dataset (DATASET_NAME=...)
make tune-dataset      # sweep weights against the stored tune dataset
make experiment        # tune-dataset + eval-dataset + dataset links

make up / down / logs  # the Qdrant stack
make ps                # show running containers
make fmt / lint        # ruff
make clean             # remove caches and build artifacts
make smoke             # end-to-end check against a running stack
```

Every target takes overrides: `make ingest LIMIT=500`,
`make search QUERY="surfers" STRATEGY=dense`, `make api PORT=8210`.

**Port note.** Host 8100 is already bound by an unrelated `api-api-1` stack on
this machine, so the API defaults to **8110**. `make api` runs a `check-port`
guard first and refuses to start on a bound port rather than failing silently.

**pytest note.** The venv is created isolated (no `--system-site-packages`), so
nothing leaks from the user site anymore. The suite sets
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so third-party plugins (e.g. the `langsmith`
plugin that pulls `deepeval` → `openai` → `distro`) do not load.

### Model choice

SigLIP2 base is the default because it is **Apache-2.0 and self-hostable**.
Alternatives, and why they were not:

- **jina-clip-v2** — strong multilingual, but weights are **CC-BY-NC**:
  non-commercial self-hosting only.
- **Cohere Embed 4** — highest measured recall (77.4% R@1 vs SigLIP2's 63.6%
  on a 1k MS-COCO test), but **hosted and paid**.

Swap with `MM_SIGLIP_MODEL`, or replace the encoder class for a hosted API.

---

## Layout

```
src/mmsearch/
  schema.py       collections, indexes, quantization
  strategies.py   the five query strategies
  embeddings.py   SigLIP2 + ColBERT wrappers
  ingest.py       parquet loader + indexer
  evaluate.py     Recall@k, MRR, nDCG, ANN-vs-exact, golden-set splits
  cli.py          setup / index / search / eval / describe
  api.py          FastAPI service
  config.py       settings
tests/
  test_metrics.py               pure, no dependencies
  test_golden.py                golden-set construction and asset-level splits
  test_api.py                   HTTP surface, engine stubbed (no GPU)
  test_qdrant_integration.py    needs a live server
```

```bash
make test              # 23 unit tests (metrics, golden splits, HTTP surface)
make test-integration  # 8 tests against a live Qdrant
make test-all
```

The API tests stub the engine, so they never load the model and never touch
the GPU — `TestClient` is used *without* its context manager, because entering
it fires the lifespan that would load SigLIP2.

---

## Scaling notes

- **Quantization** is not a datatype: the originals are kept and a compressed
  copy is added for the ANN pass, then candidates are rescored. Binary
  quantization requires rescoring and 3–5x oversampling, or recall loss is
  severe.
- **IDF scoping** (1.19+): `idf` search params scope BM25 statistics to a
  payload-filtered corpus, so one tenant's corpus does not contaminate
  another's BM25 scoring. Payload partitioning alone does *not* isolate IDF.
- **Multitenancy**: `is_tenant=true` on the tenant keyword index tells Qdrant
  to keep each tenant's vectors together for sequential reads.
- **ACORN** (1.16+) for heavily filtered queries where the filter is more
  selective than the vector similarity.
- **Model migration** (1.18+): named vector fields can be added to an
  existing collection, so switching embedding models does not require a new
  collection. Dual-write, backfill with `UpdateVectors`, then cut over.
