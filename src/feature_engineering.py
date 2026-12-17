from __future__ import annotations

from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "data" / "features"


DATASETS = {
    "train": INPUT_DIR / "train_clean.csv",
    "validation": INPUT_DIR / "validation_clean.csv",
    "december": INPUT_DIR / "december_clean.csv",
}


# Features used by the final model.
MODEL_FEATURES = [
    "distance",
    "weight",
    "month",
    "day_of_week",
    "day_of_year",
    "weight_is_missing",
    "weight_is_negative",
    "pickup",
    "delivery",
    "equipment",
    "route",
]


REQUIRED_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
]


# ============================================================
# VALIDATION
# ============================================================

def validate_input(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Validate required input columns and dataset integrity."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing required columns: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{dataset_name}: Dataset is empty."
        )


def validate_date_features(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Validate generated date features."""

    if df["date"].isna().any():
        invalid_count = int(df["date"].isna().sum())

        raise ValueError(
            f"{dataset_name}: "
            f"{invalid_count} invalid or missing dates detected."
        )

    if not df["month"].between(1, 12).all():
        raise ValueError(
            f"{dataset_name}: Month values outside 1-12."
        )

    if not df["day_of_week"].between(0, 6).all():
        raise ValueError(
            f"{dataset_name}: Weekday values outside 0-6."
        )

    if not df["day_of_year"].between(1, 366).all():
        raise ValueError(
            f"{dataset_name}: Day-of-year values outside 1-366."
        )


def validate_generated_features(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Ensure all model features were generated."""

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"{dataset_name}: Feature creation failed: "
            f"{missing_features}"
        )

    for column in [
        "weight_is_missing",
        "weight_is_negative",
    ]:
        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"{dataset_name}: Invalid indicator values "
                f"in {column}."
            )

    if df["route"].isna().any():
        raise ValueError(
            f"{dataset_name}: Missing route values detected."
        )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """Create consistent features for all datasets."""

    df = df.copy()

    print(f"\nProcessing: {dataset_name.upper()}")

    validate_input(
        df,
        dataset_name,
    )

    original_shape = df.shape

    # --------------------------------------------------------
    # 1. DATE FEATURES
    # --------------------------------------------------------

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df["month"] = (
        df["date"]
        .dt.month
        .astype("Int8")
    )

    df["day_of_week"] = (
        df["date"]
        .dt.dayofweek
        .astype("Int8")
    )

    df["day_of_year"] = (
        df["date"]
        .dt.dayofyear
        .astype("Int16")
    )

    validate_date_features(
        df,
        dataset_name,
    )

    # --------------------------------------------------------
    # 2. WEIGHT MISSING INDICATOR
    # --------------------------------------------------------

    df["weight_is_missing"] = (
        df["weight"]
        .isna()
        .astype("int8")
    )

    # --------------------------------------------------------
    # 3. NEGATIVE WEIGHT INDICATOR
    # --------------------------------------------------------

    df["weight_is_negative"] = (
        df["weight"]
        .lt(0)
        .fillna(False)
        .astype("int8")
    )

    # --------------------------------------------------------
    # 4. ROUTE FEATURE
    # --------------------------------------------------------

    pickup = (
        df["pickup"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

    delivery = (
        df["delivery"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

    df["route"] = (
        pickup + " -> " + delivery
    )

    # --------------------------------------------------------
    # 5. FEATURE VALIDATION
    # --------------------------------------------------------

    validate_generated_features(
        df,
        dataset_name,
    )

    if len(df) != original_shape[0]:
        raise RuntimeError(
            f"{dataset_name}: Row count changed during "
            "feature engineering."
        )

    # --------------------------------------------------------
    # 6. SAVE FEATURE DATASET
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / f"{dataset_name}_features.csv"
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"Original shape: {original_shape}")
    print(f"Feature shape: {df.shape}")
    print("Added features: 6")

    print("\nModel features:")

    for feature in MODEL_FEATURES:
        print(f"  - {feature}")

    print(
        f"\nSaved: {output_path.relative_to(ROOT_DIR)}"
    )

    return df


# ============================================================
# MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 65)
    print("FREIGHT RATE FEATURE ENGINEERING")
    print("=" * 65)

    for dataset_name, input_path in DATASETS.items():

        if not input_path.exists():
            raise FileNotFoundError(
                f"Input dataset not found: {input_path}"
            )

        df = pd.read_csv(
            input_path,
            dtype={
                "load_id": "string",
            },
        )

        create_features(
            df,
            dataset_name,
        )

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()