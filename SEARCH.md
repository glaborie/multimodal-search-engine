# Search strategies

All four strategies query the same index (`mm_assets`, plus `mm_rerank` for
`rerank`). What differs is **how candidates are produced and scored** — and
therefore what the score number means.

| | What it does | Score | Cost* | Needs |
|---|---|---|---|---|
| `dense` | One ANN query against the `siglip` vector (768d shared text+image space) | cosine similarity (~0.1–0.2) | ~23 ms | model only |
| `hybrid` | Two prefetches in one Qdrant Query call: BM25 over `caption` **+** dense vector, fused server-side | fused rank score (~0.5) | ~20 ms | text index |
| `rerank` | Dense recall of 100 candidates, then ColBERT MAX_SIM re-scores them from `mm_rerank` | MaxSim, unnormalized (~30) | ~33 ms | `mm_rerank` populated |
| `diverse` | Dense recall, then MMR re-selection penalising near-duplicates | cosine (~0.1–0.2) | ~13 ms | model only |

\* Median latency measured on this machine with a 1,000-asset Flickr8k index
on CPU, `limit=10`. Absolute numbers depend on hardware and index size; the
ranking between strategies is the useful part.

**Scores are not comparable across strategies.** `0.54` from `hybrid` is not
"less similar" than `31.1` from `rerank`; each lives on its own scale. Only
compare ranks within one strategy.

## `dense` — pure semantics

Text goes through SigLIP's text tower, images through the image tower, both
into one space. So a text query can match a photo that was never captioned
that way. It generalises across paraphrase and modality, and it is the
cheapest. What it cannot do is exact wording: names, numbers, quoted
phrases, "no parking".

Example: *"a sign that says no parking"* returned a man playing guitar —
semantically "outdoor scene with a person", lexically nothing.

## `hybrid` — semantics + exact words (the default)

The lexical leg is a `TextQuery` scored with BM25 directly off the `caption`
payload's text index — no sparse vectors. The dense leg is the same vector as
`dense`. Qdrant fuses both legs in a single request, so there is no extra
round trip: hybrid was actually *faster* than dense on this index (~20 ms vs
~23 ms).

Same query, hybrid surfaced *"Two men are standing beside a sign that
says…"* at #2 — the lexical leg does what the embedding could not. That
combination is why it is the CLI/UI default.

Fusion knobs: `--fusion rrf` (equal weights), `rrf_weighted` (tuned weights,
default from the CLI/UI), `dbsf` (distribution-based, no parameters). Note
`POST /search/text` defaults to plain `rrf`, while the CLI and `/ui` use
`rrf_weighted` — same candidates, slightly different ordering.

Limitation: the lexical leg only sees the indexed caption text, so it cannot
match words that were never written down.

Measured honestly, the tuned weights are **0.1 / 0.9** and the lexical leg is
neutral on this dataset: on held-out captions, hybrid and dense both score
R@1 0.695 on the validation half, inside overlapping 95% intervals. An
earlier version of the README claimed hybrid +1.7 R@1; that came from an
evaluation leak (the query was also the indexed caption), not from fusion.
See `README.md` for the corrected sweep.

## `rerank` — precision on top of recall

Two stages. Stage 1 pulls `candidate_limit` (100) dense candidates. Stage 2
re-scores *only those* with ColBERT token-level multivectors (`MAX_SIM`),
which is much better at fine-grained detail — counts, attributes,
relationships — than one pooled vector.

It cannot rescue recall: anything stage 1 missed is invisible to stage 2.
And because it reorders a fixed candidate pool, it is the most expensive per
result (~33 ms here).

The `"no parking"` example shows the failure mode honestly: rerank's top hits
were *"A couple in a parking lot"*, *"a man carrying a sign that says free
hug"*, *"A girl is in a parking lot jumping rope"* — it rewarded the literal
token "parking" over the intent. Late interaction is a token matcher, not a
reasoner.

Also: stage 2 embeds `req.text`, so image queries through `rerank`
effectively rerank against an empty string. Use `similar` for
image-to-image. And it needs the rerank collection — indexing with
`--no-rerank` leaves `mm_rerank` empty and this strategy refuses to run.

## `diverse` — same matcher, different selection policy

No new index: dense retrieval, then MMR (`diversity=0.5`) picks each next
result to balance similarity-to-query against similarity-to-already-picked
results. It does not change *what matches*, only *which of the matching items
you see*, so it is for browsing rather than precision.

With `"a dog"` it kept the top hit but reshuffled the tail, dropping
near-identical frames in favour of visually different scenes.

Caveat: `diversity` is not exposed in the HTTP body yet, so via `/ui` and
`POST /search/text` it is fixed at 0.5.

## Which to pick

- **`hybrid`** — the shipped default; matches dense on held-out captions
  here, and wins when the query carries exact wording the caption also uses
  (`"no parking"`, names, numbers).
- **`dense`** — when the query is conceptual, the wording will not appear in
  captions, or you are going cross-modal. On Flickr8k it is the better of the
  two.
- **`rerank`** — when ordering matters more than latency and the
  distinguishing detail is fine-grained (how many, which colour, who is
  holding what). Pair it with `candidate_limit` >= 100.
- **`diverse`** — broad queries where the first page fills with
  near-duplicates.

## See also

These are not four competing models; they are four Qdrant capabilities —
named vectors, `TextQuery` + BM25, multivectors with `MAX_SIM`, and MMR —
which is what makes them comparable on one index. See `ARCHITECTURE.md` for
the collection layout and `README.md` for the API surface.
