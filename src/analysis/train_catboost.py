from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from preprocessing import (
    prepare_features,
    CATEGORICAL_FEATURES,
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
    print("CATBOOST: FREIGHT RATE PREDICTION")
    print("=" * 60)

    # Load data
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # Chronological split
    train = df[df["date"] < "2025-08-01"].copy()

    validation = df[
        (df["date"] >= "2025-08-01") &
        (df["date"] < "2025-10-01")
    ].copy()

    # Prepare features
    X_train = prepare_features(train)
    X_validation = prepare_features(validation)

    y_train = train["posted_rate"]
    y_validation = validation["posted_rate"]

    # CatBoost categorical handling
    for column in CATEGORICAL_FEATURES:
        X_train[column] = (
            X_train[column].fillna("Unknown").astype(str)
        )

        X_validation[column] = (
            X_validation[column].fillna("Unknown").astype(str)
        )

    print("\nDATA SHAPES")
    print("-" * 60)

    print("Training:", X_train.shape)
    print("Validation:", X_validation.shape)

    # Initialize model
    model = CatBoostRegressor(
        iterations=2000,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5,
        random_seed=42,
        verbose=200,
        early_stopping_rounds=150,
        allow_writing_files=False,
    )

    # Train
    print("\nTRAINING CATBOOST...")

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(X_validation, y_validation),
        use_best_model=True,
    )

    # Predict
    predictions = model.predict(X_validation)

    # Evaluate
    metrics = calculate_metrics(
        y_validation,
        predictions,
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(
        "\nBest iteration:",
        model.get_best_iteration()
    )

    # Save model
    model_path = MODEL_DIR / "catboost_model.cbm"

    model.save_model(str(model_path))

    # Save metrics
    results = pd.DataFrame([
        {
            "Model": "CatBoost",
            **metrics,
            "Best_Iteration": model.get_best_iteration(),
        }
    ])

    results_path = (
        EVALUATION_DIR / "catboost_results.csv"
    )

    results.to_csv(results_path, index=False)

    print("\nSAVED FILES")
    print("-" * 60)
    print("Model:", model_path)
    print("Results:", results_path)

    print("\nCATBOOST TRAINING COMPLETED")


if __name__ == "__main__":
    main()