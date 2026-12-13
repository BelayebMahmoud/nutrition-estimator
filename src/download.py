"""Download only the configured Food-101 classes from the Hugging Face mirror (ethz/food101).

The full Food-101 archive is ~5 GB; our 22 classes x 400 images are ~0.5 GB. The Hugging Face
copy is the official dataset: its "train" split is Food-101's train list and its "validation"
split is Food-101's official test list, so the train/test separation is preserved.

Two steps (run both, with `python -m src.subset` in between):
    python -m src.download --list     # list image ids per class -> data/raw/food-101/meta/
    python -m src.subset              # sample train/val/test ids -> data/splits.json
    python -m src.download --images   # fetch only the sampled images
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import load_config, resolve
from src.subset import FOOD101_DIR

API = "https://datasets-server.huggingface.co"
DATASET = "ethz/food101"
# Hugging Face split name -> (Food-101 meta file, id prefix that keeps the splits distinguishable)
SPLITS = {"train": ("train", "tr"), "validation": ("test", "te")}
PAGE = 100  # maximum rows per request allowed by the dataset server


def _get_json(url: str, retries: int = 5) -> dict:
    """GET with exponential backoff: the free server sometimes rate-limits or times out."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - any network error is retried the same way
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def class_names() -> list[str]:
    """Label names in the dataset's own order (label id = index)."""
    info = _get_json(f"{API}/info?dataset={DATASET}")
    return info["dataset_info"]["default"]["features"]["label"]["names"]


def list_class(hf_split: str, label: int) -> list[tuple[int, str]]:
    """(row index, image URL) for every image of one class in one split."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": hf_split,
                "where": f'"label"={label}',
                "offset": offset,
                "length": PAGE,
            }
        )
        page = _get_json(f"{API}/filter?{query}")
        rows += [(r["row_idx"], r["row"]["image"]["src"]) for r in page["rows"]]
        offset += PAGE
        if offset >= page["num_rows_total"]:
            return rows


def write_listing(cfg: dict) -> None:
    """Write Food-101-style meta/{train,test}.txt plus a private id -> URL map."""
    root = resolve(cfg["data"]["root"]) / FOOD101_DIR
    (root / "meta").mkdir(parents=True, exist_ok=True)
    names = class_names()
    urls: dict[str, str] = {}
    for hf_split, (meta_name, prefix) in SPLITS.items():
        lines = []
        for cls in cfg["data"]["classes"]:
            for row_idx, url in list_class(hf_split, names.index(cls)):
                image_id = f"{cls}/{prefix}{row_idx}"
                lines.append(image_id)
                urls[image_id] = url
            print(f"{hf_split:10s} {cls:20s} {sum(x.startswith(cls + '/') for x in lines)} images")
        (root / "meta" / f"{meta_name}.txt").write_text("\n".join(lines), encoding="utf-8")
    (root / "urls.json").write_text(json.dumps(urls), encoding="utf-8")


def _fetch(job: tuple[str, Path]) -> bool:
    url, path = job
    if path.exists() and path.stat().st_size > 0:
        return True  # resumable: skip what is already on disk
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            path.write_bytes(data)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(2**attempt)
    return False


def download_images(cfg: dict, workers: int = 16) -> None:
    """Fetch every image listed in data/splits.json into images/<class>/<id>.jpg."""
    root = resolve(cfg["data"]["root"]) / FOOD101_DIR
    urls = json.loads((root / "urls.json").read_text(encoding="utf-8"))
    splits = json.loads(resolve(cfg["data"]["splits_file"]).read_text(encoding="utf-8"))
    jobs = []
    for image_id in sorted({i for ids in splits.values() for i in ids}):
        path = root / "images" / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((urls[image_id], path))
    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(_fetch, jobs))
    print(f"{sum(ok)}/{len(jobs)} images in {(time.time() - start) / 60:.1f} min")
    if not all(ok):
        raise SystemExit("some images failed: rerun to resume")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the Food-101 subset from Hugging Face.")
    parser.add_argument("--config", default="config.yaml")
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument("--list", action="store_true", help="list image ids per class")
    step.add_argument("--images", action="store_true", help="download the sampled images")
    args = parser.parse_args()
    cfg = load_config(args.config)
    write_listing(cfg) if args.list else download_images(cfg)


if __name__ == "__main__":
    main()
