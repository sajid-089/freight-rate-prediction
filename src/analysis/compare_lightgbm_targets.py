from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from preprocessing import prepare_features


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/features/train_features.csv"

ORIGINAL_MODEL_PATH = (
    ROOT / "outputs/models/lightgbm_model.joblib"
)

LOG_MODEL_PATH = (
    ROOT / "outputs/models/lightgbm_log_model.joblib"
)

OUTPUT_DIR = ROOT / "outputs/error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions):

    residuals = predictions - y_true

    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),
        "R2": r2_score(y_true, predictions),
        "Bias": np.mean(residuals),
    }


def analyze_rate_group(y_true, predictions, threshold):

    mask = y_true >= threshold

    if mask.sum() == 0:
        return {
            "Shipments": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Bias": np.nan,
            "Underprediction_%": np.nan,
        }

    actual = y_true[mask]
    predicted = predictions[mask]

    return {
        "Shipments": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "Bias": np.mean(predicted - actual),
        "Underprediction_%": (
            np.mean(predicted < actual) * 100
        ),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 75)
    print("ORIGINAL LIGHTGBM vs LOG LIGHTGBM")
    print("OUT-OF-SAMPLE AUG-SEP VALIDATION COMPARISON")
    print("=" * 75)

    # Load labeled dataset

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    validation = df[
        (df["date"] >= "2025-08-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    print("\nVALIDATION DATA")
    print("-" * 75)

    print("Shape:", validation.shape)

    if len(validation) != 9429:
        raise ValueError(
            f"Expected 9429 validation rows, found {len(validation)}"
        )

    X_validation = prepare_features(validation)

    y_true = validation["posted_rate"].to_numpy()

    # --------------------------------------------------
    # LOAD ORIGINAL LIGHTGBM
    # --------------------------------------------------

    print("\nLOADING ORIGINAL LIGHTGBM...")

    original_pipeline = joblib.load(
        ORIGINAL_MODEL_PATH
    )

    print("Artifact type:", type(original_pipeline).__name__)

    if not hasattr(original_pipeline, "predict"):
        raise TypeError(
            "Original LightGBM artifact is not a prediction pipeline."
        )

    original_predictions = original_pipeline.predict(
        X_validation
    )

    original_predictions = np.maximum(
        original_predictions, 0
    )

    # --------------------------------------------------
    # LOAD LOG LIGHTGBM
    # --------------------------------------------------

    print("\nLOADING LOG LIGHTGBM...")

    log_package = joblib.load(LOG_MODEL_PATH)

    if not isinstance(log_package, dict):
        raise TypeError(
            "Log LightGBM artifact is not a dictionary package."
        )

    log_preprocessor = log_package["preprocessor"]
    log_model = log_package["model"]

    target_transform = log_package["target_transform"]

    log_features = [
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

    missing = [
        feature
        for feature in log_features
        if feature not in X_validation.columns
    ]

    if missing:
        raise ValueError(
            f"Missing log model features: {missing}"
        )

    X_log = X_validation[log_features]

    X_log_processed = log_preprocessor.transform(
        X_log
    )

    log_predictions_transformed = log_model.predict(
        X_log_processed
    )

    if target_transform == "log1p":

        log_predictions = np.expm1(
            log_predictions_transformed
        )

    else:

        log_predictions = log_predictions_transformed

    log_predictions = np.maximum(
        log_predictions, 0
    )

    # --------------------------------------------------
    # OVERALL COMPARISON
    # --------------------------------------------------

    original_metrics = calculate_metrics(
        y_true,
        original_predictions
    )

    log_metrics = calculate_metrics(
        y_true,
        log_predictions
    )

    comparison = pd.DataFrame(
        {
            "Original LightGBM": original_metrics,
            "Log LightGBM": log_metrics,
        }
    ).T

    print("\nOVERALL MODEL COMPARISON")
    print("-" * 75)

    print(comparison.round(4))

    # --------------------------------------------------
    # HIGH-VALUE SHIPMENT ANALYSIS
    # --------------------------------------------------

    thresholds = [5000, 7000, 10000, 15000, 20000]

    rate_results = []

    for threshold in thresholds:

        original_result = analyze_rate_group(
            y_true,
            original_predictions,
            threshold
        )

        log_result = analyze_rate_group(
            y_true,
            log_predictions,
            threshold
        )

        rate_results.append(
            {
                "Threshold": f"${threshold:,}+",
                "Model": "Original LightGBM",
                **original_result,
            }
        )

        rate_results.append(
            {
                "Threshold": f"${threshold:,}+",
                "Model": "Log LightGBM",
                **log_result,
            }
        )

    rate_comparison = pd.DataFrame(rate_results)

    print("\nHIGH-VALUE SHIPMENT COMPARISON")
    print("-" * 75)

    print(
        rate_comparison.round(2).to_string(index=False)
    )

    # --------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------

    results = validation[
        [
            "load_id",
            "date",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "posted_rate",
        ]
    ].copy()

    results.rename(
        columns={"posted_rate": "actual_rate"},
        inplace=True
    )

    results["original_prediction"] = original_predictions
    results["log_prediction"] = log_predictions

    results["original_absolute_error"] = np.abs(
        results["actual_rate"]
        - results["original_prediction"]
    )

    results["log_absolute_error"] = np.abs(
        results["actual_rate"]
        - results["log_prediction"]
    )

    results["original_residual"] = (
        results["original_prediction"]
        - results["actual_rate"]
    )

    results["log_residual"] = (
        results["log_prediction"]
        - results["actual_rate"]
    )

    results["error_difference"] = (
        results["original_absolute_error"]
        - results["log_absolute_error"]
    )

    # Positive error difference means log model is better.

    results.to_csv(
        OUTPUT_DIR / "lightgbm_target_comparison_predictions.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "lightgbm_target_comparison_metrics.csv"
    )

    rate_comparison.to_csv(
        OUTPUT_DIR / "lightgbm_high_value_comparison.csv",
        index=False
    )

    # --------------------------------------------------
    # TOP ERRORS
    # --------------------------------------------------

    print("\nTOP 15 LOG MODEL ERRORS")
    print("-" * 75)

    worst = results.nlargest(
        15,
        "log_absolute_error"
    )

    print(
        worst[
            [
                "pickup",
                "delivery",
                "distance",
                "actual_rate",
                "original_prediction",
                "log_prediction",
                "original_absolute_error",
                "log_absolute_error",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nFILES SAVED")
    print("-" * 75)

    print("1. lightgbm_target_comparison_predictions.csv")
    print("2. lightgbm_target_comparison_metrics.csv")
    print("3. lightgbm_high_value_comparison.csv")

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":
    main()