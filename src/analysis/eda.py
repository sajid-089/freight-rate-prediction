from pathlib import Path

import pandas as pd


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


DATASETS = {
    "train": INPUT_DIR / "train_clean.csv",
    "validation": INPUT_DIR / "validation_clean.csv",
    "december": INPUT_DIR / "december_clean.csv"
}


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def create_features(df):

    df = df.copy()

    # Ensure datetime format
    df["date"] = pd.to_datetime(df["date"])

    # Route feature
    df["route"] = (
        df["pickup"].astype(str)
        + " -> "
        + df["delivery"].astype(str)
    )

    # Temporal features
    df["month"] = df["date"].dt.month

    df["day_of_week"] = df["date"].dt.dayofweek

    df["day_of_year"] = df["date"].dt.dayofyear

    # Weight quality indicators
    df["weight_is_missing"] = (
        df["weight"].isna().astype(int)
    )

    df["weight_is_negative"] = (
        (df["weight"] < 0).astype(int)
    )

    return df


# ==================================================
# PROCESS DATASETS
# ==================================================

def process_dataset(name, file_path):

    print(f"\n{'=' * 55}")
    print(f"FEATURE ENGINEERING: {name.upper()}")
    print("=" * 55)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    original_shape = df.shape

    featured_df = create_features(df)

    # Verify row count is unchanged
    if len(featured_df) != len(df):
        raise ValueError("Unexpected row count change.")

    # Save engineered dataset
    output_path = OUTPUT_DIR / f"{name}_features.csv"

    featured_df.to_csv(output_path, index=False)

    print("Original shape:", original_shape)
    print("New shape:", featured_df.shape)

    print("\nNew features:")

    new_features = [
        "route",
        "month",
        "day_of_week",
        "day_of_year",
        "weight_is_missing",
        "weight_is_negative"
    ]

    print(featured_df[new_features].head().to_string(index=False))

    print("\nSaved:", output_path.relative_to(ROOT))


# ==================================================
# MAIN EXECUTION
# ==================================================

def main():

    for name, file_path in DATASETS.items():

        process_dataset(name, file_path)

    print("\n" + "=" * 55)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()