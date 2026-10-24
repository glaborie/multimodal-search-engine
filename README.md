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

Flickr8k test split, 1000 images × 5 independent human captions. Each caption
is a natural-language query whose correct answer is the image it describes —
a free, unbiased golden set.

**Methodology note.** An earlier version of this README reported hybrid
beating dense by +15 Recall@1 points. That number was wrong, and the reason
is worth recording: the first evaluation used only `caption_0` per image —
the caption that is *literally the stored payload text*. BM25 was near-trivially
matching the query against the exact string it had indexed. Using all five
captions removed that crutch and the result reversed.

Weights are tuned on one half of the golden set and validated on the other,
**split by asset** so an image's captions never straddle the split.

Two golden-set defects were found and fixed during development, and both
inflated hybrid. They chain, and the second hides the first:

| Golden set | queries/half | queries/asset | dense R@1 | hybrid R@1 | Apparent result |
|---|---|---|---|---|---|
| only `caption_0` (the indexed text) | — | 1.0 | 0.830 | 0.980 | hybrid +15 |
| split bug kept only `caption_0` | 150 | 0.5 | 0.720 | 0.853 | hybrid +12 |
| **all 5 captions, split fixed** | **750** | **2.5** | **0.727** | **0.744** | **hybrid +1.7** |

The second row is the instructive one. The split bug dropped captions 2..M of
every asset — no asset leaked across the split, so isolation held — but the
only captions that survived were the ones *indexed into the payload*, so the
self-match leak returned through the back door while the split still looked
correct. The tell is the **queries-per-asset ratio**: 150 queries over 300
assets is 0.5 captions per image, which is impossible for a set built from
five captions each.

`tests/test_golden.py` now asserts the split invariant — no asset on both
sides, both halves covering every asset, every caption of an asset kept
together — so a half that silently shrinks fails the suite instead of
producing a beautiful, meaningless number.

### Fusion weight sweep (full set, 1500 queries)

Weights are `(lexical, dense)` in prefetch declaration order, at `k=2`.
The reference rows are the three fusion modes you can actually run:

| Configuration | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| `dense` only — no fusion | 0.713 | 0.922 | 0.965 | 0.804 | 0.842 |
| Qdrant's server-default RRF (equal weights, server's own `k`) | 0.644 | 0.915 | 0.959 | 0.766 | 0.812 |
| explicit `k=2`, weights `0.5 / 0.5` | 0.651 | 0.916 | 0.959 | 0.770 | 0.815 |
| DBSF (no parameters) | 0.644 | 0.849 | 0.911 | 0.738 | 0.777 |

Then the sweep over weights at `k=2`:

| weights | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| 0.1 / 0.9 | 0.713 | 0.931 | 0.971 | 0.808 | 0.847 |
| 0.2 / 0.8 | 0.718 | 0.927 | 0.970 | 0.814 | 0.851 |
| **0.3 / 0.7** | **0.729** | **0.931** | **0.965** | **0.817** | **0.852** |
| 0.4 / 0.6 | 0.725 | 0.921 | 0.963 | 0.812 | 0.847 |
| 0.5 / 0.5 | 0.651 | 0.916 | 0.959 | 0.770 | 0.815 |
| 0.7 / 0.3 | 0.491 | 0.880 | 0.947 | 0.655 | 0.725 |
| 0.9 / 0.1 | 0.438 | 0.671 | 0.884 | 0.557 | 0.628 |
| 0.0 / 1.0 (dense only) | 0.713 | 0.922 | 0.965 | 0.804 | 0.842 |

Three things to read off this table:

1. **The `0.0 / 1.0` row reproduces the dense baseline exactly** (0.713 / 0.804
   / 0.842). That is the sanity check on the weighting implementation: zeroing
   the lexical leg must give back pure dense search.
2. **Qdrant's default equal weights are worse than dense alone** (R@1 0.644
   vs 0.713), and DBSF is worse still (0.644, with a much weaker R@5 of
   0.849). The BM25 leg fires on common words like *"dog"* and *"snow"* and
   drags the semantic ranking down. This is precisely why the skill says to
   sweep weights on labels instead of shipping defaults.
3. **Repeated runs of the same configuration vary by ~±0.002 R@1** (the
   `0.5 / 0.5` row has been observed at 0.649, 0.651 and 0.644 across runs).
   The cause is tie-breaking in the ANN candidate set, not measurement error
   in the metric. Treat differences below ~0.005 R@1 as noise.

The chosen default is therefore **0.3 / 0.7** (`MM_RRF_WEIGHTS`).

### The three fusion modes are genuinely different

`--fusion` selects the mechanism, and the names say exactly what each does:

| Flag | What it builds | Result |
|---|---|---|
| `--fusion rrf` | `FusionQuery(fusion=Fusion.RRF)` — Qdrant's server default | R@1 0.644 |
| `--fusion rrf_weighted` | `RrfQuery(rrf=Rrf(k, weights))` — explicit weights | R@1 0.729 |
| `--fusion dbsf` | `FusionQuery(fusion=Fusion.DBSF)` | R@1 0.644 |

`rrf_weighted` is the default everywhere — CLI and API — so the tuned weights
apply unless you explicitly ask for Qdrant's own. The default is the tuned
configuration, not a synonym for it; `--fusion rrf` is how you reproduce the
server default for comparison.

### Held-out validation (750 queries, never used for tuning)

The golden set is split **by asset** into a `tune` half and a `holdout` half,
so an image's five captions never straddle the split. The weights above were
chosen on the tune half; the holdout numbers are the ones that count.

| Strategy | Split | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | Latency |
|---|---|---|---|---|---|---|---|
| `dense` | tune | 0.699 | 0.917 | 0.965 | 0.793 | 0.834 | 19.9ms |
| `hybrid` (tuned 0.3/0.7) | tune | 0.712 | 0.919 | 0.960 | 0.805 | 0.841 | 26.7ms |
| `dense` | **holdout** | 0.727 | 0.927 | 0.964 | 0.815 | 0.850 | 20.9ms |
| `hybrid` (tuned 0.3/0.7) | **holdout** | **0.744** | **0.943** | **0.969** | **0.828** | **0.862** | 17.4ms |

**+1.7 Recall@1, +1.6 Recall@5, +1.3 MRR@10, +1.2 nDCG@10 over dense alone**
on the held-out half — data that played no part in choosing the weights.

The tune half shows the same direction at a similar size (+1.3 R@1, +1.2
MRR@10), which is the useful corroboration: the gain is not a quirk of one
half, it shows up in both independently. That is a modest gain — honestly
modest — but a real one that generalizes.

For scale, the *same* hybrid strategy with Qdrant's default equal weights
measured R@1 0.644, i.e. **worse than running dense alone**. Fusion is not
automatically an improvement; the weights are the whole story.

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
| `GET /schema` | collection layout |
| `GET /health` | liveness + Qdrant version |

**Why `similar` is not a path parameter.** Asset ids are built from the
dataset and shard names, so they contain `/`
(`jxie~flickr8k:data~test-00000...`). A path segment cannot hold a slash,
and percent-encoding does not rescue it: the ASGI server decodes `%2F`
*before* routing, so the route still fails to match with a 404. Asset ids are
therefore URL-safe at ingest time (slashes become `~`), and the endpoint
takes the id as a query parameter or in a POST body — the body form needs no
escaping at all.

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
| `MM_RRF_WEIGHTS` | `[0.3, 0.7]` | weighted-RRF weights, `(lexical, dense)` |
| `MM_RERANK_CANDIDATE_LIMIT` | `100` | must exceed the final limit |

---

## Makefile

`make help` lists every target. The common ones:

```bash
make test              # unit tests — no external services
make test-integration  # against a live Qdrant
make ingest            # embed + index      (LIMIT=1000)
make api               # start the API      (PORT=8110)
make api-bg            # background + api-stop / api-health / api-smoke
make search            # query              (QUERY="..." STRATEGY=hybrid)
make similar           # image-to-image     (ASSET_ID=...)
make rerank            # late interaction
make eval              # measure quality
make tune              # sweep fusion weights on the tune split
make validate          # score on the held-out split
make up / down / logs  # the Qdrant stack
make fmt / lint        # ruff
```

Every target takes overrides: `make ingest LIMIT=500`,
`make search QUERY="surfers" STRATEGY=dense`, `make api PORT=8210`.

**Port note.** Host 8100 is already bound by an unrelated `api-api-1` stack on
this machine, so the API defaults to **8110**. `make api` runs a `check-port`
guard first and refuses to start on a bound port rather than failing silently.

**pytest note.** The venv inherits system site-packages, which registers a
`langsmith` pytest plugin that pulls in `deepeval` → `openai` → `distro`
(missing). The Makefile exports `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so the suite
loads only what it needs.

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
