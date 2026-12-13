"""Phase 0 smoke tests: the package imports and config.yaml has the keys later phases rely on."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports() -> None:
    import src  # noqa: F401


def test_config_has_required_sections() -> None:
    # Failing here early is cheaper than a KeyError halfway through a Colab run.
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for key in ("seed", "data", "model", "train", "smoke", "inference", "paths"):
        assert key in config, f"config.yaml is missing '{key}'"
