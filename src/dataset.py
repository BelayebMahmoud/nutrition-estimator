"""PyTorch dataset and loaders for the Food-101 subset."""

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import resolve, seed_worker
from src.subset import FOOD101_DIR

DEFAULT_AUGMENT = {"crop_scale_min": 0.6, "color_jitter": 0.2, "eval_resize_ratio": 1.14}


def build_transform(
    image_size: int,
    mean: list[float],
    std: list[float],
    train: bool,
    augment: dict | None = None,
):
    """Augment only for training; val/test get a deterministic resize + center crop."""
    a = {**DEFAULT_AUGMENT, **(augment or {})}
    normalize = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if train:
        # Mild augmentation: dish photos vary in framing, orientation and lighting.
        jitter = a["color_jitter"]
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(a["crop_scale_min"], 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(jitter, jitter, jitter),
                *normalize,
            ]
        )
    return transforms.Compose(
        [
            # Resize slightly larger then center-crop (256 -> 224): the standard ImageNet eval.
            transforms.Resize(int(image_size * a["eval_resize_ratio"])),
            transforms.CenterCrop(image_size),
            *normalize,
        ]
    )


class FoodSubset(Dataset):
    """Images listed as 'class/id' ids, labelled by their position in `classes`."""

    def __init__(self, ids: list[str], classes: list[str], image_dir: Path, transform) -> None:
        self.ids = ids
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image_id = self.ids[i]
        # convert("RGB"): a few Food-101 images are grayscale; the model needs 3 channels.
        image = Image.open(self.image_dir / f"{image_id}.jpg").convert("RGB")
        return self.transform(image), self.class_to_idx[image_id.split("/")[0]]


def load_splits(cfg: dict[str, Any], smoke: bool = False) -> tuple[dict[str, list[str]], list[str]]:
    """Read data/splits.json; in smoke mode keep only a few classes and images."""
    splits = json.loads(resolve(cfg["data"]["splits_file"]).read_text(encoding="utf-8"))
    classes = list(cfg["data"]["classes"])
    if smoke:
        s = cfg["smoke"]
        classes = classes[: s["num_classes"]]
        splits = {
            name: [
                i
                for c in classes
                for i in [x for x in ids if x.startswith(c + "/")][: s["images_per_class"]]
            ]
            for name, ids in splits.items()
        }
    return splits, classes


def make_loaders(
    cfg: dict[str, Any], smoke: bool = False
) -> tuple[dict[str, DataLoader], list[str]]:
    """Build train/val/test DataLoaders with seeded shuffling and workers."""
    splits, classes = load_splits(cfg, smoke)
    t = cfg["train"]
    image_dir = resolve(cfg["data"]["root"]) / FOOD101_DIR / "images"
    generator = torch.Generator().manual_seed(cfg["seed"])
    # Smoke runs are tiny: worker start-up on Windows costs more than it saves.
    workers = cfg["smoke"]["num_workers"] if smoke else t["num_workers"]
    loaders = {}
    for name, ids in splits.items():
        train = name == "train"
        transform = build_transform(t["image_size"], t["mean"], t["std"], train, t["augment"])
        loaders[name] = DataLoader(
            FoodSubset(ids, classes, image_dir, transform),
            batch_size=t["batch_size"],
            shuffle=train,
            num_workers=workers,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=workers > 0,
        )
    return loaders, classes
