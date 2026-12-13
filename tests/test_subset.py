"""Leakage tests: committed splits must be disjoint, balanced and drawn from the right sources."""

import json

import pytest

from src.config import resolve
from src.subset import FOOD101_DIR, find_duplicates, make_splits


@pytest.fixture(scope="module")
def splits(cfg: dict) -> dict[str, list[str]]:
    return json.loads(resolve(cfg["data"]["splits_file"]).read_text(encoding="utf-8"))


def test_splits_are_disjoint(splits: dict) -> None:
    train, val, test = (set(splits[k]) for k in ("train", "val", "test"))
    assert not train & val
    assert not train & test
    assert not val & test


def test_no_duplicates_within_a_split(splits: dict) -> None:
    for name, ids in splits.items():
        assert len(ids) == len(set(ids)), name


def test_splits_are_balanced(splits: dict, cfg: dict) -> None:
    d = cfg["data"]
    expected = {
        "train": d["train_per_class"],
        "val": d["val_per_class"],
        "test": d["test_per_class"],
    }
    for name, per_class in expected.items():
        for cls in d["classes"]:
            assert sum(i.startswith(cls + "/") for i in splits[name]) == per_class, (name, cls)


def test_only_configured_classes(splits: dict, cfg: dict) -> None:
    allowed = set(cfg["data"]["classes"])
    assert {i.split("/")[0] for ids in splits.values() for i in ids} == allowed


def test_known_duplicates_are_excluded(splits: dict, cfg: dict) -> None:
    dup_file = resolve(cfg["data"]["duplicates_file"])
    dropped = set(json.loads(dup_file.read_text(encoding="utf-8")))
    assert not dropped & {i for ids in splits.values() for i in ids}


def test_no_identical_image_content_across_or_within_splits(splits: dict, cfg: dict) -> None:
    # Id checks alone miss Food-101's byte-identical photos stored under different ids.
    image_dir = resolve(cfg["data"]["root"]) / FOOD101_DIR / "images"
    if not (image_dir / f"{splits['test'][0]}.jpg").exists():
        pytest.skip("images not downloaded (run python -m src.download)")
    assert find_duplicates(splits, image_dir) == {}


def test_make_splits_excludes_after_shuffle() -> None:
    train = {"a": [f"a/{i}" for i in range(10)]}
    test = {"a": [f"a/t{i}" for i in range(5)]}
    base = make_splits(train, test, ["a"], 6, 3, 2, seed=1)
    drop = base["train"][0]
    fixed = make_splits(train, test, ["a"], 6, 3, 2, seed=1, exclude=frozenset({drop}))
    assert drop not in fixed["train"]
    assert fixed["train"][:5] == base["train"][1:]  # only shifted by one, not reshuffled


def test_make_splits_is_deterministic_and_disjoint() -> None:
    train = {"a": [f"a/{i}" for i in range(10)]}
    test = {"a": [f"a/t{i}" for i in range(5)]}
    s1 = make_splits(train, test, ["a"], 6, 3, 2, seed=1)
    s2 = make_splits(train, test, ["a"], 6, 3, 2, seed=1)
    assert s1 == s2
    assert not set(s1["train"]) & set(s1["val"])
    assert all(i.startswith("a/t") for i in s1["test"])  # test only from the official test list


def test_make_splits_rejects_too_few_images() -> None:
    with pytest.raises(ValueError):
        make_splits({"a": ["a/1"]}, {"a": ["a/t1"]}, ["a"], 5, 5, 1, seed=0)
