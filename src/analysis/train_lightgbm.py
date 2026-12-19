from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from sklearn.pipeline import Pipeline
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
    print("LIGHTGBM: FREIGHT RATE PREDICTION")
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

    # Prepare features and target
    X_train = prepare_features(train)
    X_validation = prepare_features(validation)

    y_train = train["posted_rate"]
    y_validation = validation["posted_rate"]

    print("\nDATA SHAPES")
    print("-" * 60)

    print("Training:", X_train.shape)
    print("Validation:", X_validation.shape)

    # Preprocessing
    print("\nPREPROCESSING...")

    preprocessor = create_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)

    X_validation_processed = preprocessor.transform(
        X_validation
    )

    print("Processed training:", X_train_processed.shape)
    print("Processed validation:", X_validation_processed.shape)

    # Initialize LightGBM
    model = LGBMRegressor(
        objective="regression",
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        reg_lambda=5,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    print("\nTRAINING LIGHTGBM...")

    model.fit(
        X_train_processed,
        y_train,
        eval_set=[
            (X_validation_processed, y_validation)
        ],
        callbacks=[
            early_stopping(150, verbose=True),
            log_evaluation(200),
        ],
    )

    # Predictions
    predictions = model.predict(X_validation_processed)

    # Evaluation
    metrics = calculate_metrics(
        y_validation,
        predictions,
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nBest iteration:", model.best_iteration_)

    # Save complete fitted pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    model_path = MODEL_DIR / "lightgbm_model.joblib"

    joblib.dump(pipeline, model_path)

    # Save evaluation results
    results = pd.DataFrame([
        {
            "Model": "LightGBM",
            **metrics,
            "Best_Iteration": model.best_iteration_,
        }
    ])

    results_path = EVALUATION_DIR / "lightgbm_results.csv"

    results.to_csv(results_path, index=False)

    print("\nSAVED FILES")
    print("-" * 60)

    print("Model:", model_path)
    print("Results:", results_path)

    print("\nLIGHTGBM TRAINING COMPLETED")


if __name__ == "__main__":
    main()