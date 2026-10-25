"""Tests for the golden-set construction and splitting.

Two invariants matter here:

* Queries must be **held out** from the index. ``caption_0`` is stored in the
  ``caption`` payload and BM25-indexed, so using it as a query lets the
  lexical leg match the answer verbatim and inflates hybrid recall.
* Splitting must happen at the *asset* level: an image's captions all
  describe the same picture, so a query-level split would leak the image
  into both halves and inflate the held-out numbers.
"""

from __future__ import annotations

from mmsearch.evaluate import GoldenCase, build_golden_set, split_golden


class FakeAsset:
    def __init__(self, asset_id: str, caption: str, alts: list[str] | None = None):
        self.asset_id = asset_id
        self.caption = caption
        self.alt_captions = alts or []


def test_queries_come_from_alt_captions_not_the_indexed_caption():
    assets = [
        FakeAsset("a", "indexed a", ["held a1", "held a2"]),
        FakeAsset("b", "indexed b", ["held b1"]),
    ]
    golden = build_golden_set(assets)
    assert len(golden) == 2
    assert {c.query for c in golden} == {"held a1", "held b1"}


def test_indexed_caption_is_never_a_query():
    assets = [FakeAsset("a", "indexed a", ["held a1", "held a2", "held a3"])]
    golden = build_golden_set(assets, captions_per_asset=5)
    assert "indexed a" not in {c.query for c in golden}


def test_assets_without_alt_captions_are_skipped():
    assets = [FakeAsset("a", "indexed a"), FakeAsset("b", "indexed b", ["held b"])]
    golden = build_golden_set(assets)
    assert [c.query for c in golden] == ["held b"]


def test_captions_per_asset_caps_held_out_queries():
    assets = [FakeAsset("a", "indexed", ["h1", "h2", "h3"])]
    assert len(build_golden_set(assets, captions_per_asset=2)) == 2


def test_alt_captions_add_queries_for_the_same_asset():
    assets = [FakeAsset("a", "first", ["second", "third"])]
    golden = build_golden_set(assets, captions_per_asset=5)
    assert len(golden) == 2
    # every query points at the same single relevant item
    assert all(c.relevant_ids == {"a"} for c in golden)


def test_split_is_by_asset_not_by_query():
    assets = [FakeAsset(f"a{i}", f"cap {i}", ["alt", "alt2"]) for i in range(4)]
    golden = build_golden_set(assets, captions_per_asset=5)

    tune = split_golden(golden, "tune")
    holdout = split_golden(golden, "holdout")

    tune_assets = {aid for c in tune for aid in c.asset_ids}
    holdout_assets = {aid for c in holdout for aid in c.asset_ids}

    # no image may appear on both sides
    assert not (tune_assets & holdout_assets)
    # and together they must cover every asset
    assert tune_assets | holdout_assets == {f"a{i}" for i in range(4)}
    # both halves must be non-empty: an even query count per asset used to
    # push every asset into the same bucket
    assert tune_assets and holdout_assets


def test_split_gives_both_halves_with_four_captions_per_asset():
    # Regression: an even number of queries per asset made every asset's
    # first query land on an odd index, so the whole set went to one half.
    assets = [FakeAsset(f"a{i}", f"cap {i}", ["h1", "h2", "h3", "h4"]) for i in range(4)]
    golden = build_golden_set(assets, captions_per_asset=5)
    tune = split_golden(golden, "tune")
    holdout = split_golden(golden, "holdout")
    assert len(tune) == 8 and len(holdout) == 8


def test_split_all_returns_everything():
    assets = [FakeAsset(f"a{i}", f"cap {i}", [f"alt {i}"]) for i in range(6)]
    golden = build_golden_set(assets)
    assert split_golden(golden, "all") == golden


def test_split_keeps_every_caption_of_an_asset_together():
    assets = [FakeAsset("a", "first", ["second", "third"])]
    golden = build_golden_set(assets, captions_per_asset=5)

    tune = split_golden(golden, "tune")
    holdout = split_golden(golden, "holdout")

    # both held-out captions of asset "a" land in the same bucket
    assert len(tune) == 2 or len(holdout) == 2
    assert len(tune) == 0 or len(holdout) == 0


def test_golden_case_relevant_ids_is_a_set():
    case = GoldenCase(query="q", relevant_ids={"a", "b"})
    assert isinstance(case.relevant_ids, set)
    assert len(case.relevant_ids) == 2


def test_golden_to_records_uses_inputs_and_expectations():
    from mmsearch.evaluate import golden_to_records

    golden = [
        GoldenCase(query="held out one", relevant_ids={"a"}),
        GoldenCase(query="held out two", relevant_ids={"b"}),
    ]
    records = golden_to_records(golden)
    assert records == [
        {
            "inputs": {"query": "held out one"},
            "expectations": {"relevant_asset_ids": ["a"]},
        },
        {
            "inputs": {"query": "held out two"},
            "expectations": {"relevant_asset_ids": ["b"]},
        },
    ]


def test_golden_records_never_contain_the_indexed_caption():
    from mmsearch.evaluate import golden_to_records

    assets = [FakeAsset("a", "indexed a", ["held a1", "held a2"])]
    records = golden_to_records(build_golden_set(assets, captions_per_asset=5))
    assert [r["inputs"]["query"] for r in records] == ["held a1", "held a2"]
    assert all(r["inputs"]["query"] != "indexed a" for r in records)


def test_records_to_golden_round_trips():
    from mmsearch.evaluate import golden_to_records, records_to_golden

    golden = [
        GoldenCase(query="a dog", relevant_ids={"a"}),
        GoldenCase(query="a cat", relevant_ids={"b"}),
    ]
    loaded = records_to_golden(golden_to_records(golden))
    assert [(c.query, c.relevant_ids) for c in loaded] == [
        (c.query, c.relevant_ids) for c in golden
    ]
    # asset_ids are reconstructed from the expectations, so a loaded set can
    # still be split by asset if someone asks for it.
    assert all(c.asset_ids == sorted(c.relevant_ids) for c in loaded)


def test_records_to_golden_skips_malformed_records():
    from mmsearch.evaluate import records_to_golden

    records = [
        {"inputs": {"query": "good"}, "expectations": {"relevant_asset_ids": ["a"]}},
        {"inputs": {}, "expectations": {"relevant_asset_ids": ["b"]}},
        {"inputs": {"query": "no expectation"}, "expectations": {}},
        {"expectations": {"relevant_asset_ids": ["c"]}},
    ]
    assert [c.query for c in records_to_golden(records)] == ["good"]
