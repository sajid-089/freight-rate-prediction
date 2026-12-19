from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "features" / "train_features.csv"

CATBOOST_PATH = ROOT / "outputs" / "models" / "catboost_log_model.cbm"

LIGHTGBM_PATH = ROOT / "outputs" / "models" / "lightgbm_log_model.joblib"

OUTPUT_DIR = ROOT / "outputs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "month",
    "day_of_week",
    "day_of_year",
    "weight_is_missing",
    "weight_is_negative",
]

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# LOAD OCTOBER HOLDOUT
# ============================================================

print("=" * 60)
print("OCTOBER HOLDOUT EVALUATION")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

october = df[
    (df["date"] >= "2025-10-01")
    & (df["date"] < "2025-11-01")
].copy()

print("\nOCTOBER DATA")
print("-" * 60)
print("Shape:", october.shape)
print("Date range:", october["date"].min(), "to", october["date"].max())

X_test = october[FEATURES].copy()
y_test = october["posted_rate"].values

for column in CATEGORICAL_FEATURES:
    X_test[column] = X_test[column].fillna("Unknown").astype(str)

print("Features:", X_test.shape)
print("Actual targets:", len(y_test))


# ============================================================
# CATBOOST LOG EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("CATBOOST LOG")
print("=" * 60)

catboost_model = CatBoostRegressor()
catboost_model.load_model(str(CATBOOST_PATH))

catboost_log_predictions = catboost_model.predict(X_test)

catboost_predictions = np.expm1(catboost_log_predictions)
catboost_predictions = np.clip(catboost_predictions, 0, None)

catboost_mae = mean_absolute_error(y_test, catboost_predictions)
catboost_rmse = np.sqrt(mean_squared_error(y_test, catboost_predictions))
catboost_r2 = r2_score(y_test, catboost_predictions)

print(f"MAE:  {catboost_mae:.4f}")
print(f"RMSE: {catboost_rmse:.4f}")
print(f"R2:   {catboost_r2:.4f}")


# ============================================================
# LIGHTGBM LOG EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("LIGHTGBM LOG")
print("=" * 60)

saved = joblib.load(LIGHTGBM_PATH)

preprocessor = saved["preprocessor"]
lightgbm_model = saved["model"]

X_test_transformed = preprocessor.transform(X_test)

lightgbm_log_predictions = lightgbm_model.predict(
    X_test_transformed
)

lightgbm_predictions = np.expm1(lightgbm_log_predictions)
lightgbm_predictions = np.clip(lightgbm_predictions, 0, None)

lightgbm_mae = mean_absolute_error(y_test, lightgbm_predictions)
lightgbm_rmse = np.sqrt(mean_squared_error(y_test, lightgbm_predictions))
lightgbm_r2 = r2_score(y_test, lightgbm_predictions)

print(f"MAE:  {lightgbm_mae:.4f}")
print(f"RMSE: {lightgbm_rmse:.4f}")
print(f"R2:   {lightgbm_r2:.4f}")


# ============================================================
# COMPARISON
# ============================================================

results = pd.DataFrame([
    {
        "model": "CatBoost Log",
        "MAE": catboost_mae,
        "RMSE": catboost_rmse,
        "R2": catboost_r2,
    },
    {
        "model": "LightGBM Log",
        "MAE": lightgbm_mae,
        "RMSE": lightgbm_rmse,
        "R2": lightgbm_r2,
    },
])

results = results.sort_values("MAE")

print("\n" + "=" * 60)
print("FINAL OCTOBER COMPARISON")
print("=" * 60)

print(results.to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "october_model_comparison.csv",
    index=False
)


# ============================================================
# SAVE PREDICTION DETAILS
# ============================================================

predictions_df = pd.DataFrame({
    "actual_rate": y_test,
    "catboost_log_prediction": catboost_predictions,
    "lightgbm_log_prediction": lightgbm_predictions,
})

predictions_df["catboost_absolute_error"] = abs(
    predictions_df["actual_rate"]
    - predictions_df["catboost_log_prediction"]
)

predictions_df["lightgbm_absolute_error"] = abs(
    predictions_df["actual_rate"]
    - predictions_df["lightgbm_log_prediction"]
)

predictions_df.to_csv(
    OUTPUT_DIR / "october_predictions_comparison.csv",
    index=False
)

print("\nSAVED FILES")
print("-" * 60)
print(OUTPUT_DIR / "october_model_comparison.csv")
print(OUTPUT_DIR / "october_predictions_comparison.csv")

print("\nOCTOBER EVALUATION COMPLETED")