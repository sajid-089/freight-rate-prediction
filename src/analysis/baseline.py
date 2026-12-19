from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/features/train_features.csv"
OUTPUT_DIR = ROOT / "outputs/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def main():

    print("=" * 55)
    print("BASELINE MODEL: FREIGHT RATE PREDICTION")
    print("=" * 55)

    # Load training dataset
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # Chronological split
    train = df[df["date"] < "2025-08-01"].copy()

    validation = df[
        (df["date"] >= "2025-08-01") &
        (df["date"] < "2025-10-01")
    ].copy()

    holdout = df[
        (df["date"] >= "2025-10-01") &
        (df["date"] < "2025-11-01")
    ].copy()

    print("\nDATA SPLIT")
    print("-" * 55)

    for name, data in [
        ("Training", train),
        ("Validation", validation),
        ("Holdout", holdout),
    ]:
        print(
            f"{name}: {len(data):,} rows | "
            f"{data['date'].min().date()} to "
            f"{data['date'].max().date()}"
        )

    # Separate target
    y_train = train["posted_rate"]
    y_validation = validation["posted_rate"]
    y_holdout = holdout["posted_rate"]

    # Baseline prediction: training median
    baseline_prediction = y_train.median()

    validation_predictions = np.full(
        len(validation),
        baseline_prediction,
    )

    holdout_predictions = np.full(
        len(holdout),
        baseline_prediction,
    )

    # Evaluate
    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions,
    )

    holdout_metrics = calculate_metrics(
        y_holdout,
        holdout_predictions,
    )

    results = pd.DataFrame(
        [
            {
                "Dataset": "Validation",
                **validation_metrics,
            },
            {
                "Dataset": "Holdout",
                **holdout_metrics,
            },
        ]
    )

    print("\nBASELINE PREDICTION")
    print("-" * 55)
    print(f"Training median rate: ${baseline_prediction:,.2f}")

    print("\nEVALUATION RESULTS")
    print("-" * 55)
    print(results.to_string(index=False))

    # Save results
    output_path = OUTPUT_DIR / "baseline_results.csv"

    results.to_csv(output_path, index=False)

    print(f"\nResults saved: {output_path}")

    print("\nBASELINE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()