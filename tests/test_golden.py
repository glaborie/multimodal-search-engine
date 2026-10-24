"""Tests for the golden-set construction and splitting.

Splitting must happen at the *asset* level: an image's captions all describe
the same picture, so a query-level split would leak the image into both
halves and inflate the held-out numbers.
"""

from __future__ import annotations

from mmsearch.evaluate import GoldenCase, build_golden_set, split_golden


class FakeAsset:
    def __init__(self, asset_id: str, caption: str, alts: list[str] | None = None):
        self.asset_id = asset_id
        self.caption = caption
        self.alt_captions = alts or []


def test_one_query_per_asset_by_default():
    assets = [FakeAsset("a", "cap a"), FakeAsset("b", "cap b")]
    golden = build_golden_set(assets)
    assert len(golden) == 2
    assert {c.query for c in golden} == {"cap a", "cap b"}


def test_alt_captions_add_queries_for_the_same_asset():
    assets = [FakeAsset("a", "first", ["second", "third"])]
    golden = build_golden_set(assets, captions_per_asset=5)
    assert len(golden) == 3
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


def test_split_all_returns_everything():
    assets = [FakeAsset(f"a{i}", f"cap {i}") for i in range(6)]
    golden = build_golden_set(assets)
    assert split_golden(golden, "all") == golden


def test_split_keeps_every_caption_of_an_asset_together():
    assets = [FakeAsset("a", "first", ["second", "third"])]
    golden = build_golden_set(assets, captions_per_asset=5)

    tune = split_golden(golden, "tune")
    holdout = split_golden(golden, "holdout")

    # all three captions of asset "a" land in the same bucket
    assert len(tune) == 3 or len(holdout) == 3
    assert len(tune) == 0 or len(holdout) == 0


def test_golden_case_relevant_ids_is_a_set():
    case = GoldenCase(query="q", relevant_ids={"a", "b"})
    assert isinstance(case.relevant_ids, set)
    assert len(case.relevant_ids) == 2
