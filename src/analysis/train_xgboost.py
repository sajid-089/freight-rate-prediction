from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from preprocessing import (
    prepare_features,
    create_preprocessor,
)


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/features/train_features.csv"

MODEL_DIR = ROOT / "outputs/models"
EVALUATION_DIR = ROOT / "outputs/evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, predictions):

    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),
        "R2": r2_score(y_true, predictions),
    }


def main():

    print("=" * 60)
    print("XGBOOST: FREIGHT RATE PREDICTION")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    train = df[df["date"] < "2025-08-01"].copy()

    validation = df[
        (df["date"] >= "2025-08-01") &
        (df["date"] < "2025-10-01")
    ].copy()

    X_train = prepare_features(train)
    X_validation = prepare_features(validation)

    y_train = train["posted_rate"]
    y_validation = validation["posted_rate"]

    print("\nPREPROCESSING...")

    preprocessor = create_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)

    print("Training:", X_train_processed.shape)
    print("Validation:", X_validation_processed.shape)

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=5,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=150,
    )

    print("\nTRAINING XGBOOST...")

    model.fit(
        X_train_processed,
        y_train,
        eval_set=[
            (X_validation_processed, y_validation)
        ],
        verbose=200,
    )

    predictions = model.predict(X_validation_processed)

    metrics = calculate_metrics(
        y_validation,
        predictions,
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nBest iteration:", model.best_iteration)

    pipeline = {
        "preprocessor": preprocessor,
        "model": model,
    }

    model_path = MODEL_DIR / "xgboost_model.joblib"
    joblib.dump(pipeline, model_path)

    results = pd.DataFrame([
        {
            "Model": "XGBoost",
            **metrics,
            "Best_Iteration": model.best_iteration,
        }
    ])

    results_path = EVALUATION_DIR / "xgboost_results.csv"
    results.to_csv(results_path, index=False)

    print("\nSAVED FILES")
    print("-" * 60)

    print("Model:", model_path)
    print("Results:", results_path)

    print("\nXGBOOST TRAINING COMPLETED")


if __name__ == "__main__":
    main()