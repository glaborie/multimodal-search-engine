# Multimodal Search Engine — architecture notes

A retrieval engine that treats embeddings as a **multi-modal, multi-representation
index** rather than a single vector space for RAG.

## Why this is not "RAG with pictures"

Classic RAG collapses every document into one text embedding and stores it in one
collection with one vector field. That design throws away almost everything
embeddings can do. This engine is built around four capabilities that a
text-only RAG index cannot express:

| Capability | Mechanism in Qdrant |
|---|---|
| **Cross-modal retrieval** — query with text, match images; query with an image, match text | named vectors in a shared embedding space (`siglip`) |
| **Late interaction** — token/patch-level matching instead of one pooled vector | multivectors with `MultiVectorConfig(MAX_SIM)` |
| **Multi-representation fusion** — combine semantic, lexical and late-interaction evidence in one round trip | Query API `prefetch` + RRF/DBSF fusion |
| **Non-vector signals** — exact term, regex, numeric and date predicates | payload indexes, `TextQuery`, filters |

## Collection layout

Two collections, deliberately split (see *Why two collections* below):

### `mm_assets` — the dense + lexical index

Named vectors on every point:

| Field | Model | Dim | Distance | Purpose |
|---|---|---|---|---|
| `siglip` | SigLIP2 base (shared text+image space) | 768 | Cosine | cross-modal: text→image and image→text |
| `siglip_text` | SigLIP2 text tower | 768 | Cosine | text-only semantic, stronger than the shared tower on long queries |

Plus a **full-text payload index** on `caption` with `scoring` enabled, so Qdrant
1.20 can serve BM25 directly from the payload — no sparse vector to generate,
no backfill, no `avg_len` calibration.

Payload schema:

| Field | Type | Notes |
|---|---|---|
| `caption` | text | indexed with BM25 scoring |
| `asset_id` | keyword | stable external id |
| `modality` | keyword | `image` today; the schema does not force image-only |
| `source` | keyword | dataset / tenant partition |
| `tags` | keyword[] | filterable |
| `width`, `height` | integer | |
| `bytes` | integer | |
| `created_at` | datetime | |

### `mm_rerank` — the late-interaction index

Multivector field `colbert` (or `colpali` for image patches), `MAX_SIM` comparator,
**HNSW disabled** (`m=0`). Points are keyed by the same `asset_id` as `mm_assets`.

## Why two collections

The Qdrant migration skill states it plainly:

> Co-locating large multi-vectors (especially ColBERT) with dense vectors degrades
> ALL queries, even those only using dense. At millions of points, users report
> 13s latency dropping to 2s after removing ColBERT.

The same guidance appears in the multivector tutorial: multivectors used for
reranking should have `hnsw_config=m=0`, because the HNSW graph is never used
for them. Keeping them in the same collection means every dense query still pays
the I/O cost of a second, much larger vector on each point.

Splitting into two collections means:
- dense queries never touch multivector storage;
- the rerank collection can be dropped or rebuilt independently;
- each collection can have its own lifecycle (the rerank index is disposable —
  it is derived data, rebuildable from `mm_assets`).

Trade-off, stated honestly: fusion across two collections cannot happen inside a
single Query API call, so the second-stage rescore is a second round trip. That
is the correct trade at this scale — the alternative is paying the storage tax
on every dense query forever.

## Query strategies

All strategies are implemented in `mmsearch/strategies.py` and selectable per
request.

### `dense` — single-stage, cross-modal

One `query_points` call, `using="siglip"`. Text queries embed with the text
tower, image queries embed with the image tower; both land in the same space.

### `hybrid` — dense + BM25, fused in one request

Qdrant 1.20's `TextQuery` scores BM25 straight off the full-text payload index,
so lexical and semantic evidence fuse in a **single** round trip:

```
prefetch: [ {query: TextQuery(caption, query), limit: N},   # lexical
            {query: siglip_vector,          limit: N} ]    # semantic
outer query: fusion(RRF | DBSF)
```

Note the ordering constraint from the combining skill: `$score[i]` indexes
prefetches **in declaration order**, so reordering the `prefetch` list silently
shifts which weight applies to which retriever.

### `rerank` — two-stage, late interaction

Stage 1 is a dense or hybrid prefetch that returns a candidate pool. Stage 2
rescores those candidates against the `colbert` multivector using `MAX_SIM`.

Candidate depth matters: `prefetch_limit` must be comfortably above the final
`limit`, otherwise reranking has nothing to reorder. The skill's rule of thumb
for grouped chunk-level points is `prefetch_limit >= final_limit * expected_chunks_per_document`.

### `similar` — image-to-image (recommendation API)

Uses the recommendation API seeded with an existing asset's vectors, so
"more like this image" never needs the query image to be re-embedded as text.

## Evaluation

Retrieval quality is measured, not asserted. `mmsearch/evaluate.py` builds a
golden set from the dataset's own ground truth (Flickr30k captions are
paired with their image ids) and reports:

- **Recall@k** — did the correct image appear at all
- **MRR@10** — how high it ranked
- **nDCG@10** — graded ranking quality

and, per the diagnosis skill, an **ANN recall check**: the same query run
approximately and with `exact=true`, so a quality drop can be attributed to the
index rather than to the model or the data.

Baseline order of operations, cheapest first (from the diagnosis skill):
1. exact search — if exact is bad, the model or data is at fault, not Qdrant;
2. approximate vs exact — isolates HNSW tuning;
3. quantization on/off — isolates precision loss;
4. only then tune HNSW `m` / `ef_construct` / `hnsw_ef`.

## Storage and precision

Qdrant 1.20 datatypes (`turbo16`, `turbo8`, `turbo4`) compress the *original*
vectors; quantization creates a *separate* compressed copy alongside them.

The 1.20 release notes specifically call out that `float16` rounds poorly for
embeddings with a few large coordinates — **CLIP and Cohere are named** — and
that `turbo16` fixes this by applying the TurboQuant rotation first. Since
SigLIP is a CLIP-family model, `turbo16` is the right default here and `float16`
would be a quiet quality regression.

## Operational notes

- **Quantization**: any binary quantization requires rescore, and oversampling
  3–5x minimum, or recall loss is severe.
- **IDF scoping**: on 1.19+, `idf` search params can scope BM25 statistics to a
  payload-filtered corpus, so one tenant's corpus does not contaminate another
  tenant's BM25 scoring. Payload partitioning alone does *not* isolate IDF.
- **Multitenancy**: `is_tenant=true` on the tenant keyword index tells Qdrant to
  keep each tenant's vectors together for sequential reads.
- **ACORN**: for heavily filtered queries where the filter is more selective
  than the vector similarity (1.16+).
