---
name: nutrition-table
description: Build and validate data/nutrition_table.csv. Use when adding, editing or checking nutrition values for a dish class.
---

# Nutrition table

Columns, in order:
`class, kcal_per_100g, protein_g, carbs_g, fat_g, avg_portion_g, source`

Rules:
1. One row per class in `config.yaml`; the `class` value must match the Food-101 class name exactly.
2. Macros are grams per 100 g of the dish as served.
3. Every row needs a USDA FoodData Central `source` (FDC ID or URL). If you cannot verify a value, write `TODO` in that cell and tell the user. Never estimate or guess.
4. `avg_portion_g` is a typical single serving; note its source too (USDA serving size where available).
5. Validation (in a test) fails if: a class is missing, a value is non-numeric (other than an explicit TODO, which fails with a clear message), a value is negative, or `source` is empty.
6. Sanity check: `4*protein + 4*carbs + 9*fat` should be within about 20% of `kcal_per_100g`. Flag outliers, do not "fix" them silently.
