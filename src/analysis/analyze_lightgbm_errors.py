from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "outputs/models/lightgbm_log_model.joblib"
TRAIN_PATH = ROOT / "data/processed/train_clean.csv"
OUTPUT_DIR = ROOT / "outputs/error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df["route"] = (
        df["pickup"].astype(str)
        + " -> "
        + df["delivery"].astype(str)
    )

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    df["weight_is_missing"] = df["weight"].isna().astype(int)
    df["weight_is_negative"] = (df["weight"] < 0).astype(int)

    return df


print("=" * 70)
print("LIGHTGBM LOG: OUT-OF-SAMPLE VALIDATION ERROR ANALYSIS")
print("=" * 70)


# --------------------------------------------------
# 1. LOAD ORIGINAL JAN-JUL TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

saved = joblib.load(MODEL_PATH)

print("\nSaved model type:", type(saved).__name__)

if isinstance(saved, dict):

    print("Available keys:", list(saved.keys()))

    required_keys = [
        "preprocessor",
        "model",
        "target_transform",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in saved
    ]

    if missing_keys:
        raise ValueError(
            f"Model package missing keys: {missing_keys}"
        )

    preprocessor = saved["preprocessor"]
    model = saved["model"]
    target_transform = saved["target_transform"]

    features = saved.get("features")

    if features is None:
        features = [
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

    best_iteration = saved.get("best_iteration", "Unknown")

elif hasattr(saved, "predict"):

    preprocessor = None
    model = saved
    target_transform = "log1p"
    features = list(saved.feature_names_in_)
    best_iteration = "Not available"

else:
    raise TypeError(
        f"Unsupported saved model format: {type(saved)}"
    )

print("Model:", type(model).__name__)
print("Target transform:", target_transform)
print("Best iteration:", best_iteration)
print("Features:", len(features))
print("Feature list:", features)


# --------------------------------------------------
# 2. LOAD LABELED DATA AND EXTRACT AUG-SEP
# --------------------------------------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

df = pd.read_csv(TRAIN_PATH)

df["date"] = pd.to_datetime(df["date"])

val = df[
    (df["date"] >= "2025-08-01")
    & (df["date"] <= "2025-09-30")
].copy()

print("\nLabeled Aug-Sep validation shape:", val.shape)

if val.empty:
    raise ValueError("No Aug-Sep records found.")

if "posted_rate" not in val.columns:
    raise ValueError("posted_rate column missing.")

if len(val) != 9429:
    print(
        "WARNING: Expected 9429 validation rows, "
        f"but found {len(val)}."
    )


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

val = create_features(val)

missing_features = [
    feature for feature in features
    if feature not in val.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X_val = val[features]
y_true = val["posted_rate"].to_numpy()


# --------------------------------------------------
# 4. PREDICTIONS
# --------------------------------------------------

if preprocessor is not None:
    X_val_processed = preprocessor.transform(X_val)
    pred_transformed = model.predict(X_val_processed)
else:
    pred_transformed = model.predict(X_val)

if target_transform == "log1p":
    y_pred = np.expm1(pred_transformed)
else:
    y_pred = pred_transformed

y_pred = np.maximum(y_pred, 0)


# --------------------------------------------------
# 5. ERROR CALCULATION
# --------------------------------------------------

results = val[
    [
        "load_id",
        "date",
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "posted_rate",
    ]
].copy()

results.rename(
    columns={"posted_rate": "actual_rate"},
    inplace=True
)

results["predicted_rate"] = y_pred
results["residual"] = y_pred - y_true
results["absolute_error"] = np.abs(results["residual"])

results["percentage_error"] = (
    results["absolute_error"]
    / np.maximum(y_true, 1)
) * 100


# Actual rate groups
results["actual_rate_group"] = pd.cut(
    results["actual_rate"],
    bins=[0, 3000, 5000, 7000, 10000, 15000, 20000, np.inf],
    labels=[
        "0-3000",
        "3000-5000",
        "5000-7000",
        "7000-10000",
        "10000-15000",
        "15000-20000",
        "20000+",
    ],
    include_lowest=True,
)


# Distance groups
results["distance_group"] = pd.cut(
    results["distance"],
    bins=[0, 500, 1000, 1500, 2000, np.inf],
    labels=[
        "0-500",
        "500-1000",
        "1000-1500",
        "1500-2000",
        "2000+",
    ],
    include_lowest=True,
)


# --------------------------------------------------
# 6. OVERALL METRICS
# --------------------------------------------------

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
bias = np.mean(y_pred - y_true)

print("\nOVERALL METRICS")
print("-" * 70)

print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"Bias: ${bias:,.2f}")


# --------------------------------------------------
# 7. ERROR BY ACTUAL RATE
# --------------------------------------------------

print("\nERROR BY ACTUAL RATE")
print("-" * 70)

rate_analysis = results.groupby(
    "actual_rate_group",
    observed=False
).agg(
    shipments=("actual_rate", "size"),
    MAE=("absolute_error", "mean"),
    RMSE=("residual", lambda x: np.sqrt(np.mean(x ** 2))),
    bias=("residual", "mean"),
    mean_actual=("actual_rate", "mean"),
    mean_prediction=("predicted_rate", "mean"),
)

print(rate_analysis.round(2))


# --------------------------------------------------
# 8. ERROR BY DISTANCE
# --------------------------------------------------

print("\nERROR BY DISTANCE")
print("-" * 70)

distance_analysis = results.groupby(
    "distance_group",
    observed=False
).agg(
    shipments=("actual_rate", "size"),
    MAE=("absolute_error", "mean"),
    RMSE=("residual", lambda x: np.sqrt(np.mean(x ** 2))),
    bias=("residual", "mean"),
    mean_actual=("actual_rate", "mean"),
    mean_prediction=("predicted_rate", "mean"),
)

print(distance_analysis.round(2))


# --------------------------------------------------
# 9. ERROR BY EQUIPMENT
# --------------------------------------------------

print("\nERROR BY EQUIPMENT")
print("-" * 70)

equipment_analysis = results.groupby("equipment").agg(
    shipments=("actual_rate", "size"),
    MAE=("absolute_error", "mean"),
    RMSE=("residual", lambda x: np.sqrt(np.mean(x ** 2))),
    bias=("residual", "mean"),
)

print(equipment_analysis.round(2))


# --------------------------------------------------
# 10. TOP 20 LARGEST ERRORS
# --------------------------------------------------

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print("-" * 70)

worst = results.nlargest(20, "absolute_error")

print(
    worst[
        [
            "date",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "actual_rate",
            "predicted_rate",
            "absolute_error",
            "residual",
        ]
    ].round(2).to_string(index=False)
)


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "lightgbm_log_validation_errors.csv",
    index=False
)

rate_analysis.to_csv(
    OUTPUT_DIR / "lightgbm_log_errors_by_rate.csv"
)

distance_analysis.to_csv(
    OUTPUT_DIR / "lightgbm_log_errors_by_distance.csv"
)

equipment_analysis.to_csv(
    OUTPUT_DIR / "lightgbm_log_errors_by_equipment.csv"
)


print("\nFILES SAVED")
print("1. lightgbm_log_validation_errors.csv")
print("2. lightgbm_log_errors_by_rate.csv")
print("3. lightgbm_log_errors_by_distance.csv")
print("4. lightgbm_log_errors_by_equipment.csv")

print("\nANALYSIS COMPLETED")