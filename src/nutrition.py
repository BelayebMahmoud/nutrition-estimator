"""Build, validate and query the nutrition table (values per 100 g, USDA FoodData Central)."""

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve

COLUMNS = ["class", "kcal_per_100g", "protein_g", "carbs_g", "fat_g", "avg_portion_g", "source"]
NUMERIC = ["kcal_per_100g", "protein_g", "carbs_g", "fat_g", "avg_portion_g"]
# FNDDS stores nutrients under the legacy USDA nutrient numbers.
NUTRIENT_NUMBERS = {208: "kcal_per_100g", 203: "protein_g", 205: "carbs_g", 204: "fat_g"}
# Atwater factors (kcal per gram of protein, carbs, fat): used only as a sanity check.
ATWATER = {"protein_g": 4, "carbs_g": 4, "fat_g": 9}


def build_table(fndds_dir: Path, fdc_ids: dict[str, int], release: str) -> pd.DataFrame:
    """Pull per-100 g values and a typical portion for each class from the FNDDS CSV files."""
    food = pd.read_csv(fndds_dir / "food.csv", usecols=["fdc_id", "description"])
    nutrients = pd.read_csv(
        fndds_dir / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"]
    )
    portions = pd.read_csv(
        fndds_dir / "food_portion.csv", usecols=["fdc_id", "portion_description", "gram_weight"]
    )
    rows = []
    for cls, fdc_id in fdc_ids.items():
        desc = food.loc[food.fdc_id == fdc_id, "description"]
        values = nutrients[
            (nutrients.fdc_id == fdc_id) & nutrients.nutrient_id.isin(NUTRIENT_NUMBERS)
        ]
        # FNDDS "Quantity not specified" is the survey's default serving: a documented,
        # sourced "typical portion" rather than a number we pick ourselves.
        portion = portions[
            (portions.fdc_id == fdc_id)
            & portions.portion_description.str.contains("Quantity not specified", na=False)
        ]
        row = {"class": cls}
        for _, v in values.iterrows():
            row[NUTRIENT_NUMBERS[int(v.nutrient_id)]] = round(float(v.amount), 2)
        row["avg_portion_g"] = float(portion.gram_weight.iloc[0]) if len(portion) else "TODO"
        label = desc.iloc[0] if len(desc) else "UNKNOWN"
        row["source"] = f"USDA FDC {fdc_id}: {label} ({release})"
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COLUMNS).fillna("TODO")


def validate_table(table: pd.DataFrame, classes: list[str]) -> list[str]:
    """Return a list of problems (empty list = valid). Never repairs values silently."""
    problems = []
    if list(table.columns) != COLUMNS:
        problems.append(f"columns are {list(table.columns)}, expected {COLUMNS}")
        return problems
    missing = set(classes) - set(table["class"])
    if missing:
        problems.append(f"classes without a nutrition row: {sorted(missing)}")
    if table["class"].duplicated().any():
        problems.append("duplicate class rows")
    for _, row in table.iterrows():
        for col in NUMERIC:
            value = pd.to_numeric(row[col], errors="coerce")
            if pd.isna(value):
                problems.append(f"{row['class']}: {col} is not numeric ({row[col]!r})")
            elif value < 0 or (col == "avg_portion_g" and value == 0):
                problems.append(f"{row['class']}: {col} must be positive ({value})")
        if not str(row["source"]).startswith("USDA FDC"):
            problems.append(f"{row['class']}: source must cite USDA FDC")
    return problems


def atwater_outliers(table: pd.DataFrame, tolerance: float = 0.2) -> list[str]:
    """Classes whose kcal disagree with 4/4/9 kcal per gram of protein/carbs/fat by > tolerance."""
    flagged = []
    for _, row in table.iterrows():
        estimate = sum(float(row[col]) * factor for col, factor in ATWATER.items())
        kcal = float(row["kcal_per_100g"])
        if kcal and abs(estimate - kcal) / kcal > tolerance:
            flagged.append(f"{row['class']}: {kcal} kcal listed vs {estimate:.0f} from macros")
    return flagged


def load_table(path: str | Path) -> pd.DataFrame:
    """Load the nutrition table indexed by class name."""
    return pd.read_csv(resolve(path)).set_index("class")


def scaled_nutrition(row: pd.Series, factor: float) -> dict[str, float]:
    """Nutrition for one serving: per-100 g values x typical portion x portion factor."""
    grams = float(row["avg_portion_g"]) * factor
    return {
        "portion_g": round(grams),
        "kcal": round(float(row["kcal_per_100g"]) * grams / 100),
        "protein_g": round(float(row["protein_g"]) * grams / 100, 1),
        "carbs_g": round(float(row["carbs_g"]) * grams / 100, 1),
        "fat_g": round(float(row["fat_g"]) * grams / 100, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/nutrition_table.csv from USDA FNDDS.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ncfg = cfg["nutrition"]
    table = build_table(resolve(ncfg["fndds_dir"]), ncfg["fdc_ids"], ncfg["fndds_release"])
    out = resolve(cfg["data"]["nutrition_table"])
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    for msg in validate_table(table, cfg["data"]["classes"]) + atwater_outliers(table):
        print("FLAG:", msg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
