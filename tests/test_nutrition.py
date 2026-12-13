import pandas as pd

from src.config import resolve
from src.nutrition import atwater_outliers, load_table, scaled_nutrition, validate_table


def test_committed_table_is_valid(cfg: dict) -> None:
    table = pd.read_csv(resolve(cfg["data"]["nutrition_table"]))
    assert validate_table(table, cfg["data"]["classes"]) == []


def test_committed_table_passes_atwater_check(cfg: dict) -> None:
    table = pd.read_csv(resolve(cfg["data"]["nutrition_table"]))
    assert atwater_outliers(table) == []


def test_validation_flags_todo_and_missing_class() -> None:
    table = pd.DataFrame(
        [
            {
                "class": "pizza",
                "kcal_per_100g": "TODO",
                "protein_g": 1,
                "carbs_g": 1,
                "fat_g": 1,
                "avg_portion_g": 100,
                "source": "USDA FDC 1: x",
            }
        ]
    )
    problems = validate_table(table, ["pizza", "sushi"])
    assert any("sushi" in p for p in problems)
    assert any("kcal_per_100g is not numeric" in p for p in problems)


def test_scaling_uses_portion_and_factor(cfg: dict) -> None:
    row = load_table(cfg["data"]["nutrition_table"]).loc["pizza"]
    medium = scaled_nutrition(row, 1.0)
    large = scaled_nutrition(row, 1.5)
    assert medium["kcal"] == round(row["kcal_per_100g"] * row["avg_portion_g"] / 100)
    assert large["portion_g"] == round(row["avg_portion_g"] * 1.5)
