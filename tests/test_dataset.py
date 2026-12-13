import torch

from src.dataset import FoodSubset, build_transform, load_splits


def test_items_are_rgb_tensors_with_correct_labels(fake_images, cfg) -> None:
    image_dir, classes, ids = fake_images
    t = cfg["train"]
    ds = FoodSubset(ids, classes, image_dir, build_transform(64, t["mean"], t["std"], train=False))
    for i, image_id in enumerate(ids):
        x, y = ds[i]
        assert x.shape == (3, 64, 64)  # grayscale image converted to 3 channels too
        assert classes[y] == image_id.split("/")[0]


def test_eval_transform_is_deterministic(fake_images, cfg) -> None:
    image_dir, classes, ids = fake_images
    t = cfg["train"]
    ds = FoodSubset(ids, classes, image_dir, build_transform(64, t["mean"], t["std"], train=False))
    assert torch.equal(ds[0][0], ds[0][0])


def test_smoke_mode_limits_classes_and_images(cfg) -> None:
    splits, classes = load_splits(cfg, smoke=True)
    s = cfg["smoke"]
    assert len(classes) == s["num_classes"]
    for ids in splits.values():
        assert len(ids) <= s["num_classes"] * s["images_per_class"]
        assert {i.split("/")[0] for i in ids} <= set(classes)
