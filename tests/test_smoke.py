"""Config sanity: the keys and class list every module relies on."""


def test_package_imports() -> None:
    import src  # noqa: F401


def test_config_has_required_sections(cfg: dict) -> None:
    # Failing here early is cheaper than a KeyError halfway through a training run.
    for key in (
        "seed",
        "data",
        "nutrition",
        "model",
        "train",
        "smoke",
        "inference",
        "portion",
        "paths",
    ):
        assert key in cfg, f"config.yaml is missing '{key}'"


def test_class_list_size_and_uniqueness(cfg: dict) -> None:
    classes = cfg["data"]["classes"]
    assert 20 <= len(classes) <= 25
    assert len(set(classes)) == len(classes)


def test_every_class_has_a_usda_id(cfg: dict) -> None:
    assert set(cfg["nutrition"]["fdc_ids"]) == set(cfg["data"]["classes"])
