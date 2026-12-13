"""Build the train/val/test split lists for the Food-101 subset and save them to data/splits.json.

Train and val are sampled (disjointly) from Food-101's official train list; test is sampled from
the official test list. Saving exact image ids makes every later run use identical splits.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from src.config import load_config, resolve

FOOD101_DIR = "food-101"  # folder torchvision creates inside data.root


def read_official_split(meta_dir: Path, split: str) -> dict[str, list[str]]:
    """Map class -> image ids ('class/123') from Food-101's meta/<split>.txt."""
    by_class: dict[str, list[str]] = {}
    for line in (meta_dir / f"{split}.txt").read_text(encoding="utf-8").split():
        by_class.setdefault(line.split("/")[0], []).append(line)
    return by_class


def make_splits(
    official_train: dict[str, list[str]],
    official_test: dict[str, list[str]],
    classes: list[str],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, list[str]]:
    """Sample per-class splits; sorting before shuffling makes them independent of file order.

    `exclude` removes known duplicate images. It is applied AFTER shuffling, so excluding one id
    only shifts its own split by one image instead of reshuffling everything.
    """
    rng = random.Random(seed)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for cls in classes:
        pool = sorted(official_train[cls])
        rng.shuffle(pool)
        pool = [i for i in pool if i not in exclude]
        if len(pool) < n_train + n_val:
            raise ValueError(f"{cls}: only {len(pool)} train images, need {n_train + n_val}")
        splits["train"] += pool[:n_train]
        splits["val"] += pool[n_train : n_train + n_val]
        test_pool = sorted(official_test[cls])
        rng.shuffle(test_pool)
        splits["test"] += [i for i in test_pool if i not in exclude][:n_test]
    return splits


def find_duplicates(splits: dict[str, list[str]], image_dir: Path) -> dict[str, str]:
    """Byte-identical images among the sampled ones: {id_to_drop: id_kept}.

    Food-101 contains the same photo under different ids, even across its official train and
    test lists, so id-disjoint splits can still leak. Test copies are kept first, then val,
    so the evaluation sets stay stable and the training side gives the duplicate up.
    """
    seen: dict[str, str] = {}
    drop: dict[str, str] = {}
    for split in ("test", "val", "train"):
        for image_id in splits[split]:
            digest = hashlib.sha1((image_dir / f"{image_id}.jpg").read_bytes()).hexdigest()
            if digest in seen:
                drop[image_id] = seen[digest]
            else:
                seen[digest] = image_id
    return drop


def main() -> None:
    parser = argparse.ArgumentParser(description="Create data/splits.json for the subset.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="hash the downloaded images, record duplicates, and rebuild the splits without them",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    root = resolve(d["root"]) / FOOD101_DIR
    dup_file = resolve(d["duplicates_file"])
    excluded = json.loads(dup_file.read_text(encoding="utf-8")) if dup_file.exists() else {}
    out = resolve(d["splits_file"])

    if args.dedupe:
        found = find_duplicates(json.loads(out.read_text(encoding="utf-8")), root / "images")
        excluded.update(found)
        dup_file.write_text(json.dumps(excluded, indent=1, sort_keys=True), encoding="utf-8")
        print(f"{len(found)} new duplicate(s): {found}")

    splits = make_splits(
        read_official_split(root / "meta", "train"),
        read_official_split(root / "meta", "test"),
        d["classes"],
        d["train_per_class"],
        d["val_per_class"],
        d["test_per_class"],
        cfg["seed"],
        frozenset(excluded),
    )
    out.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in splits.items()}, "->", out)


if __name__ == "__main__":
    main()
