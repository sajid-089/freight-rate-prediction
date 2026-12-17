from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "processed"


DATASETS = {
    "train": DATA_DIR / "train-test.csv",
    "validation": DATA_DIR / "validation.csv",
    "december": DATA_DIR / "december-chart-inputs.csv",
}


REQUIRED_COLUMNS = {
    "train": {
        "load_id",
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "posted_rate",
    },
    "validation": {
        "load_id",
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
    },
    "december": {
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
    },
}


CATEGORICAL_COLUMNS = [
    "pickup",
    "delivery",
    "equipment",
]


NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "posted_rate",
    "predicted_rate",
]


# ============================================================
# VALIDATION
# ============================================================

def validate_required_columns(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    required = REQUIRED_COLUMNS[dataset_name]

    missing_columns = sorted(
        required - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing required columns: "
            f"{missing_columns}"
        )


def validate_identifiers(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    if "load_id" not in df.columns:
        return

    if df["load_id"].isna().any():
        raise ValueError(
            f"{dataset_name}: Missing load_id values."
        )

    if df["load_id"].str.strip().eq("").any():
        raise ValueError(
            f"{dataset_name}: Empty load_id values."
        )

    if df["load_id"].duplicated().any():
        duplicate_count = int(
            df["load_id"].duplicated().sum()
        )

        raise ValueError(
            f"{dataset_name}: Found {duplicate_count} "
            "duplicate load_id values."
        )


def validate_dates(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    invalid_dates = int(
        df["date"].isna().sum()
    )

    if invalid_dates:
        raise ValueError(
            f"{dataset_name}: Found {invalid_dates} "
            "missing or invalid dates."
        )

    return df


# ============================================================
# NUMERIC CLEANING
# ============================================================

def clean_numeric_columns(
    df: pd.DataFrame,
) -> dict[str, int]:

    conversion_errors = {}

    for column in NUMERIC_COLUMNS:

        if column not in df.columns:
            continue

        original_values = df[column]

        converted_values = pd.to_numeric(
            original_values,
            errors="coerce",
        )

        invalid_conversion = (
            original_values.notna()
            & converted_values.isna()
        )

        non_finite = (
            converted_values.notna()
            & ~np.isfinite(converted_values)
        )

        invalid_count = int(
            invalid_conversion.sum()
            + non_finite.sum()
        )

        converted_values = converted_values.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        df[column] = converted_values

        conversion_errors[column] = invalid_count

    return conversion_errors


# ============================================================
# DATA CLEANING
# ============================================================

def clean_dataset(
    dataset_name: str,
    file_path: Path,
) -> dict[str, Any]:

    print("\n" + "=" * 65)
    print(f"PROCESSING DATASET: {dataset_name.upper()}")
    print("=" * 65)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype={"load_id": "string"},
    )

    original_rows = len(df)

    print(f"Input file: {file_path.name}")
    print(f"Original shape: {df.shape}")

    if df.empty:
        raise ValueError(
            f"{dataset_name}: Dataset is empty."
        )

    # --------------------------------------------------------
    # 1. NORMALIZE COLUMN NAMES
    # --------------------------------------------------------

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    if df.columns.duplicated().any():

        duplicates = (
            df.columns[
                df.columns.duplicated()
            ].tolist()
        )

        raise ValueError(
            f"{dataset_name}: Duplicate column names: "
            f"{duplicates}"
        )

    validate_required_columns(
        df,
        dataset_name,
    )

    # --------------------------------------------------------
    # 2. CLEAN CATEGORICAL VALUES
    # --------------------------------------------------------

    for column in CATEGORICAL_COLUMNS:

        if column in df.columns:

            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
            )

            df[column] = df[column].replace(
                "",
                pd.NA,
            )

    # --------------------------------------------------------
    # 3. VALIDATE DATES
    # --------------------------------------------------------

    df = validate_dates(
        df,
        dataset_name,
    )

    # --------------------------------------------------------
    # 4. CLEAN NUMERIC VALUES
    # --------------------------------------------------------

    conversion_errors = clean_numeric_columns(
        df
    )

    # --------------------------------------------------------
    # 5. VALIDATE IDENTIFIERS
    # --------------------------------------------------------

    validate_identifiers(
        df,
        dataset_name,
    )

    # --------------------------------------------------------
    # 6. VALIDATE TARGET
    # --------------------------------------------------------

    if "posted_rate" in df.columns:

        if df["posted_rate"].isna().any():
            raise ValueError(
                f"{dataset_name}: Missing or invalid "
                "posted_rate values."
            )

        if (df["posted_rate"] <= 0).any():
            raise ValueError(
                f"{dataset_name}: Non-positive "
                "posted_rate values."
            )

    # --------------------------------------------------------
    # 7. DATA QUALITY ANALYSIS
    # --------------------------------------------------------

    duplicate_rows = int(
        df.duplicated().sum()
    )

    negative_weights = (
        int((df["weight"] < 0).sum())
        if "weight" in df.columns
        else 0
    )

    missing_values = int(
        df.isna().sum().sum()
    )

    # No rows are deleted.
    # Missing and negative weights are preserved.
    # Missing numeric values are handled downstream.

    # --------------------------------------------------------
    # 8. SAVE CLEANED DATASET
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / f"{dataset_name}_clean.csv"
    )

    df.to_csv(
        output_path,
        index=False,
    )

    # --------------------------------------------------------
    # 9. DATA QUALITY REPORT
    # --------------------------------------------------------

    print("\nDATA QUALITY SUMMARY")
    print("-" * 65)

    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate rows: {duplicate_rows}")
    print(f"Missing values: {missing_values}")
    print(f"Negative weights: {negative_weights}")

    print("\nMissing values by column:")

    missing_summary = df.isna().sum()

    print(
        missing_summary[
            missing_summary > 0
        ].to_string()
        if missing_summary.any()
        else "No missing values."
    )

    print("\nNumeric conversion errors:")

    conversion_summary = {
        column: count
        for column, count in conversion_errors.items()
        if count > 0
    }

    print(
        conversion_summary
        if conversion_summary
        else "No conversion errors."
    )

    print("\nDate range:")

    print(
        f"{df['date'].min().date()} "
        f"to {df['date'].max().date()}"
    )

    print(
        f"\nSaved: {output_path.relative_to(ROOT_DIR)}"
    )

    return {
        "dataset": dataset_name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "negative_weights": negative_weights,
        "conversion_errors": sum(
            conversion_errors.values()
        ),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main() -> None:

    reports = []

    for dataset_name, file_path in DATASETS.items():

        report = clean_dataset(
            dataset_name,
            file_path,
        )

        reports.append(report)

    report_df = pd.DataFrame(reports)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        OUTPUT_DIR / "cleaning_report.csv"
    )

    report_df.to_csv(
        report_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(
        report_df.to_string(index=False)
    )

    print(f"\nCleaning report: {report_path}")


if __name__ == "__main__":
    main()