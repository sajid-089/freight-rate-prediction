from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT / "data/processed/train_clean.csv"

ERROR_FILE = (
    ROOT / "outputs/error_analysis/worst_100_predictions.csv"
)

ERRORS_ALL_FILE = (
    ROOT / "outputs/evaluation/catboost_validation_errors.csv"
)

OUTPUT_DIR = ROOT / "outputs/error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD DATA
# =====================================================

train = pd.read_csv(TRAIN_FILE)
validation_errors = pd.read_csv(ERRORS_ALL_FILE)

train["date"] = pd.to_datetime(train["date"])
validation_errors["date"] = pd.to_datetime(
    validation_errors["date"]
)

target = "posted_rate"

print("\n" + "=" * 70)
print("EXTREME TARGET ANALYSIS")
print("=" * 70)


# =====================================================
# TARGET DISTRIBUTION
# =====================================================

print("\nTRAINING TARGET DISTRIBUTION")

print(
    train[target]
    .describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.995,
            0.999,
        ]
    )
    .round(2)
)


print("\nVALIDATION ACTUAL RATE DISTRIBUTION")

print(
    validation_errors["actual_rate"]
    .describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.995,
            0.999,
        ]
    )
    .round(2)
)


# =====================================================
# HIGH VALUE COUNTS
# =====================================================

thresholds = [3000, 5000, 7000, 10000, 15000, 20000]

print("\nHIGH VALUE SHIPMENT COUNTS")

for threshold in thresholds:

    train_count = (train[target] >= threshold).sum()

    val_count = (
        validation_errors["actual_rate"] >= threshold
    ).sum()

    print(
        f"${threshold:>6,}+ | "
        f"Train: {train_count:>5} "
        f"({train_count / len(train) * 100:.3f}%) | "
        f"Validation: {val_count:>5} "
        f"({val_count / len(validation_errors) * 100:.3f}%)"
    )


# =====================================================
# TRAINING EXTREME RECORDS
# =====================================================

print("\nTOP 20 TRAINING TARGET VALUES")

train_top = train.nlargest(20, target)

train_columns = [
    "date",
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    target,
]

print(
    train_top[train_columns]
    .to_string(index=False)
)

train_top.to_csv(
    OUTPUT_DIR / "training_extreme_rates.csv",
    index=False,
)


# =====================================================
# VALIDATION EXTREME RECORDS
# =====================================================

print("\nTOP 20 VALIDATION ACTUAL RATES")

validation_top = validation_errors.nlargest(
    20,
    "actual_rate",
)

validation_columns = [
    "date",
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "actual_rate",
    "predicted_rate",
    "absolute_error",
]

print(
    validation_top[validation_columns]
    .to_string(index=False)
)

validation_top.to_csv(
    OUTPUT_DIR / "validation_extreme_rates.csv",
    index=False,
)


# =====================================================
# EXTREME RATE DISTRIBUTION BY EQUIPMENT
# =====================================================

train["high_value"] = (
    train[target] >= 5000
).astype(int)

print("\nHIGH VALUE SHIPMENTS BY EQUIPMENT")

equipment_analysis = (
    train.groupby("equipment")
    .agg(
        total_shipments=(target, "size"),
        high_value_count=("high_value", "sum"),
        mean_rate=(target, "mean"),
        maximum_rate=(target, "max"),
    )
)

equipment_analysis["high_value_percentage"] = (
    equipment_analysis["high_value_count"]
    / equipment_analysis["total_shipments"]
    * 100
)

print(equipment_analysis.round(2))

equipment_analysis.to_csv(
    OUTPUT_DIR / "high_value_equipment_analysis.csv"
)


# =====================================================
# ROUTE FREQUENCY
# =====================================================

train["route"] = (
    train["pickup"].astype(str)
    + " -> "
    + train["delivery"].astype(str)
)

validation_errors["route"] = (
    validation_errors["pickup"].astype(str)
    + " -> "
    + validation_errors["delivery"].astype(str)
)

route_analysis = (
    validation_errors.groupby("route")
    .agg(
        count=("actual_rate", "size"),
        MAE=("absolute_error", "mean"),
        max_error=("absolute_error", "max"),
    )
    .reset_index()
)

route_analysis = route_analysis[
    route_analysis["count"] >= 5
].sort_values("MAE", ascending=False)

print("\nWORST ROUTES WITH AT LEAST 5 VALIDATION ROWS")

print(route_analysis.head(20).round(2).to_string(index=False))

route_analysis.to_csv(
    OUTPUT_DIR / "worst_routes_min5.csv",
    index=False,
)


# =====================================================
# SAVE SUMMARY
# =====================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("Output folder:", OUTPUT_DIR)