## 4. Indexing holds the dataset in RAM and redoes work

- [x] `cmd_index` does `assets = list(load_assets(...))` — every decoded PIL
  image is resident before a single vector is computed (~0.5 GB per 1k images,
  ~4 GB for the full 8k). Make `index_assets` consume an iterator.
- [x] No incremental path: a second `index --limit 2000` re-embeds everything.
  Scroll existing point ids, skip them, add `--prune` for stale points.

**Effort: S–M. Done.** (commit 5fe4132)
