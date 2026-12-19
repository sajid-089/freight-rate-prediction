from __future__ import annotations

"""Reproduce the chronological evaluation of the selected LightGBM pipeline.

The labeled training file is split by shipment date:
  * train:      2025-01-01 through 2025-07-31
  * validation: 2025-08-01 through 2025-09-30
  * holdout:    2025-10-01 through 2025-10-31

The preprocessor is fitted on the training period only. Validation and holdout
periods are transformed with that fitted preprocessor and are never used to fit
it. This script evaluates the selected log1p LightGBM configuration; it does
not recreate the earlier CatBoost/XGBoost model-search experiments.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import create_preprocessor, fit_transform_training_data, transform_new_data

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURE_FILE = ROOT_DIR / "data" / "features" / "train_features.csv"
OUTPUT_FILE = ROOT_DIR / "outputs" / "chronological_evaluation.json"

MODEL_PARAMETERS = {
    "n_estimators": 171,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 30,
    "reg_lambda": 5,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {FEATURE_FILE}. Run data cleaning and feature engineering first."
        )

    frame = pd.read_csv(FEATURE_FILE, parse_dates=["date"])
    required = {"date", "posted_rate"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Feature file is missing required columns: {sorted(missing)}")

    train = frame.loc[frame["date"].between("2025-01-01", "2025-07-31")].copy()
    validation = frame.loc[frame["date"].between("2025-08-01", "2025-09-30")].copy()
    holdout = frame.loc[frame["date"].between("2025-10-01", "2025-10-31")].copy()

    expected = {"train": 33718, "validation": 9429, "holdout": 4853}
    actual = {"train": len(train), "validation": len(validation), "holdout": len(holdout)}
    if actual != expected:
        raise ValueError(f"Chronological split row counts differ. Expected {expected}, got {actual}.")

    preprocessor = create_preprocessor()
    X_train = fit_transform_training_data(preprocessor, train)
    X_validation = transform_new_data(preprocessor, validation, "validation data")
    X_holdout = transform_new_data(preprocessor, holdout, "October holdout")

    y_train = train["posted_rate"].to_numpy(dtype=float)
    y_validation = validation["posted_rate"].to_numpy(dtype=float)
    y_holdout = holdout["posted_rate"].to_numpy(dtype=float)
    if (y_train <= 0).any() or not np.isfinite(y_train).all():
        raise ValueError("Training target must contain finite positive values for log1p.")

    model = LGBMRegressor(**MODEL_PARAMETERS)
    model.fit(X_train, np.log1p(y_train))

    validation_predictions = np.maximum(np.expm1(model.predict(X_validation)), 0)
    holdout_predictions = np.maximum(np.expm1(model.predict(X_holdout)), 0)

    result = {
        "split_rows": actual,
        "split_periods": {
            "train": "2025-01-01 to 2025-07-31",
            "validation": "2025-08-01 to 2025-09-30",
            "holdout": "2025-10-01 to 2025-10-31",
        },
        "preprocessing_fit_on": "training period only",
        "model": "LightGBM Regressor with log1p target",
        "model_parameters": MODEL_PARAMETERS,
        "validation": metrics(y_validation, validation_predictions),
        "october_holdout": metrics(y_holdout, holdout_predictions),
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved evaluation results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
