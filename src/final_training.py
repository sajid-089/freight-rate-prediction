from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from preprocessing import (
    MODEL_FEATURES,
    create_preprocessor,
    fit_transform_training_data,
    transform_new_data,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT_DIR / "data" / "features"
DATA_DIR = ROOT_DIR / "data"

OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

TRAIN_FILE = FEATURE_DIR / "train_features.csv"
VALIDATION_FILE = FEATURE_DIR / "validation_features.csv"
DECEMBER_FILE = FEATURE_DIR / "december_features.csv"

VALIDATION_TEMPLATE = (
    DATA_DIR / "validation_predictions_template.csv"
)

DECEMBER_INPUT = (
    DATA_DIR / "december_chart_inputs.csv"
)

MODEL_PATH = (
    MODEL_DIR / "final_lightgbm_log_model.joblib"
)

PREDICTIONS_DIR = ROOT_DIR / "predictions"

VALIDATION_OUTPUT = (
    PREDICTIONS_DIR / "validation_predictions.csv"
)

DECEMBER_OUTPUT = (
    PREDICTIONS_DIR / "december_predictions.csv"
)

METADATA_OUTPUT = (
    MODEL_DIR / "model_metadata.json"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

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


# ============================================================
# FILE VALIDATION
# ============================================================

def verify_required_files() -> None:
    """Verify that all required project files exist."""

    required_files = [
        TRAIN_FILE,
        VALIDATION_FILE,
        DECEMBER_FILE,
        VALIDATION_TEMPLATE,
        DECEMBER_INPUT,
    ]

    missing_files = [
        path for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        paths = "\n".join(
            str(path) for path in missing_files
        )

        raise FileNotFoundError(
            f"Required files are missing:\n{paths}"
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_datasets():

    print("\n[1/8] LOADING DATASETS")

    train_df = pd.read_csv(
        TRAIN_FILE,
        dtype={"load_id": "string"},
    )

    validation_df = pd.read_csv(
        VALIDATION_FILE,
        dtype={"load_id": "string"},
    )

    december_df = pd.read_csv(
        DECEMBER_FILE,
    )

    validation_template = pd.read_csv(
        VALIDATION_TEMPLATE,
        dtype={"load_id": "string"},
    )

    december_original = pd.read_csv(
        DECEMBER_INPUT,
    )

    print(f"Training: {train_df.shape}")
    print(f"Validation: {validation_df.shape}")
    print(f"December features: {december_df.shape}")
    print(f"Validation template: {validation_template.shape}")
    print(f"December original input: {december_original.shape}")

    return (
        train_df,
        validation_df,
        december_df,
        validation_template,
        december_original,
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_datasets(
    train_df,
    validation_df,
    december_df,
    validation_template,
    december_original,
):

    print("\n[2/8] VALIDATING DATASETS")

    # --------------------------------------------------------
    # 1. DATASET INTEGRITY
    # --------------------------------------------------------

    datasets = [
        ("Training", train_df),
        ("Validation", validation_df),
        ("December", december_df),
    ]

    for name, df in datasets:

        if df.empty:
            raise ValueError(
                f"{name}: Dataset is empty."
            )

        if len(MODEL_FEATURES) != len(set(MODEL_FEATURES)):
            raise ValueError(
                "Duplicate model features detected."
            )

        missing_features = [
            feature
            for feature in MODEL_FEATURES
            if feature not in df.columns
        ]

        if missing_features:
            raise ValueError(
                f"{name}: Missing features: {missing_features}"
            )

    # --------------------------------------------------------
    # 2. TRAINING TARGET
    # --------------------------------------------------------

    if "posted_rate" not in train_df.columns:
        raise ValueError(
            "Training dataset does not contain posted_rate."
        )

    y_train = train_df["posted_rate"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(y_train).all():
        raise ValueError(
            "Training target contains non-finite values."
        )

    if (y_train <= 0).any():
        raise ValueError(
            "Training target contains non-positive values."
        )

    # --------------------------------------------------------
    # 3. VALIDATION IDENTIFIERS
    # --------------------------------------------------------

    for name, df in [
        ("Validation", validation_df),
        ("Validation template", validation_template),
    ]:

        if "load_id" not in df.columns:
            raise ValueError(
                f"{name} does not contain load_id."
            )

        if df["load_id"].isna().any():
            raise ValueError(
                f"{name} contains missing load IDs."
            )

        if df["load_id"].duplicated().any():
            raise ValueError(
                f"{name} contains duplicate load IDs."
            )

    if validation_template.columns.tolist() != [
        "load_id",
        "predicted_rate",
    ]:
        raise ValueError(
            "Validation template must contain exactly "
            "load_id and predicted_rate."
        )

    if len(validation_df) != len(validation_template):
        raise ValueError(
            "Validation feature and template row counts differ."
        )

    if not validation_df["load_id"].reset_index(
        drop=True
    ).equals(
        validation_template["load_id"].reset_index(
            drop=True
        )
    ):
        raise ValueError(
            "Validation load_id alignment mismatch."
        )

    # --------------------------------------------------------
    # 4. DECEMBER INPUT
    # --------------------------------------------------------

    if len(december_df) != len(december_original):
        raise ValueError(
            "December feature and original input row counts differ."
        )

    if "predicted_rate" not in december_original.columns:
        raise ValueError(
            "December input does not contain predicted_rate."
        )

    if december_original["predicted_rate"].notna().any():
        raise ValueError(
            "December input already contains predictions. "
            "Expected an unfilled prediction template."
        )

    # Verify that feature engineering preserved December
    # input row order and original route information.

    alignment_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
    ]

    for column in alignment_columns:

        if column not in december_df.columns:
            raise ValueError(
                f"December features missing alignment column: {column}"
            )

        if column not in december_original.columns:
            raise ValueError(
                f"Original December input missing column: {column}"
            )

        if column == "date":

            feature_dates = pd.to_datetime(
                december_df[column],
                errors="coerce",
            )

            original_dates = pd.to_datetime(
                december_original[column],
                errors="coerce",
            )

            if not feature_dates.equals(original_dates):
                raise ValueError(
                    "December date alignment mismatch."
                )

        else:

            feature_values = (
                december_df[column]
                .astype("string")
                .fillna("<MISSING>")
                .reset_index(drop=True)
            )

            original_values = (
                december_original[column]
                .astype("string")
                .fillna("<MISSING>")
                .reset_index(drop=True)
            )

            if not feature_values.equals(original_values):
                raise ValueError(
                    f"December {column} alignment mismatch."
                )

    print("All dataset validations passed.")


# ============================================================
# PREPROCESSING
# ============================================================

def prepare_features(
    train_df,
    validation_df,
    december_df,
):

    print("\n[3/8] PREPROCESSING")

    preprocessor = create_preprocessor()

    X_train = fit_transform_training_data(
        preprocessor,
        train_df,
    )

    X_validation = transform_new_data(
        preprocessor,
        validation_df,
        "validation data",
    )

    X_december = transform_new_data(
        preprocessor,
        december_df,
        "December data",
    )

    print(f"Training matrix: {X_train.shape}")
    print(f"Validation matrix: {X_validation.shape}")
    print(f"December matrix: {X_december.shape}")

    if not (
        X_train.shape[1]
        == X_validation.shape[1]
        == X_december.shape[1]
    ):
        raise ValueError(
            "Transformed feature dimensions do not match."
        )

    if X_train.shape[0] != len(train_df):
        raise ValueError(
            "Training transformed row count mismatch."
        )

    if X_validation.shape[0] != len(validation_df):
        raise ValueError(
            "Validation transformed row count mismatch."
        )

    if X_december.shape[0] != len(december_df):
        raise ValueError(
            "December transformed row count mismatch."
        )

    print("Preprocessing completed successfully.")

    return (
        preprocessor,
        X_train,
        X_validation,
        X_december,
    )


# ============================================================
# TARGET TRANSFORMATION
# ============================================================

def prepare_target(train_df):

    print("\n[4/8] PREPARING TARGET")

    y_train = train_df["posted_rate"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(y_train).all():
        raise ValueError(
            "Training target contains non-finite values."
        )

    if (y_train <= 0).any():
        raise ValueError(
            "Training target must be strictly positive."
        )

    y_train_log = np.log1p(y_train)

    if not np.isfinite(y_train_log).all():
        raise ValueError(
            "Log-transformed target contains non-finite values."
        )

    print(f"Training targets: {len(y_train_log)}")
    print("Target transformation: log1p")

    return y_train_log


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model(
    X_train,
    y_train_log,
):

    print("\n[5/8] TRAINING LIGHTGBM MODEL")

    if X_train.shape[0] != len(y_train_log):
        raise ValueError(
            "Training features and target row counts differ."
        )

    model = LGBMRegressor(
        **MODEL_PARAMETERS
    )

    model.fit(
        X_train,
        y_train_log,
    )

    if model.n_estimators_ != MODEL_PARAMETERS["n_estimators"]:
        raise RuntimeError(
            "Unexpected number of trained estimators."
        )

    print("Training completed.")
    print(f"Estimators: {model.n_estimators_}")

    return model


# ============================================================
# PREDICTION
# ============================================================

def generate_predictions(
    model,
    X_validation,
    X_december,
):

    print("\n[6/8] GENERATING PREDICTIONS")

    validation_log_predictions = model.predict(
        X_validation
    )

    december_log_predictions = model.predict(
        X_december
    )

    if not np.isfinite(validation_log_predictions).all():
        raise ValueError(
            "Validation log predictions contain non-finite values."
        )

    if not np.isfinite(december_log_predictions).all():
        raise ValueError(
            "December log predictions contain non-finite values."
        )

    validation_predictions = np.expm1(
        validation_log_predictions
    )

    december_predictions = np.expm1(
        december_log_predictions
    )

    validation_predictions = np.maximum(
        validation_predictions,
        0,
    )

    december_predictions = np.maximum(
        december_predictions,
        0,
    )

    for name, predictions in [
        ("Validation", validation_predictions),
        ("December", december_predictions),
    ]:

        if not np.isfinite(predictions).all():
            raise ValueError(
                f"{name} predictions contain non-finite values."
            )

        if (predictions < 0).any():
            raise ValueError(
                f"{name} predictions contain negative values."
            )

    print(f"Validation predictions: {len(validation_predictions)}")
    print(f"December predictions: {len(december_predictions)}")

    return (
        validation_predictions,
        december_predictions,
    )


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(model, preprocessor, train_df):
    """Save the trained model, fitted preprocessor, and metadata."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "model_features": list(MODEL_FEATURES),
        "target_transform": "log1p",
    }

    joblib.dump(
        model_artifact,
        MODEL_PATH,
    )

    metadata = {
        "model_name": "LightGBM Regressor",
        "target_transform": "log1p",
        "training_rows": int(len(train_df)),
        "training_features": int(len(MODEL_FEATURES)),
        "n_estimators": int(model.n_estimators_),
        "model_parameters": MODEL_PARAMETERS,
        "random_state": 42,
    }

    with open(
        METADATA_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            "Model artifact was not saved."
        )

    if not METADATA_OUTPUT.is_file():
        raise RuntimeError(
            "Model metadata was not saved."
        )

    print(f"Model saved: {MODEL_PATH}")
    print(f"Metadata saved: {METADATA_OUTPUT}")


# ============================================================
# SAVE PREDICTION FILES
# ============================================================

def save_predictions(
    validation_template,
    december_original,
    validation_predictions,
    december_predictions,
):

    print("\n[7/8] SAVING PREDICTIONS")

    if len(validation_template) != len(validation_predictions):
        raise ValueError(
            "Validation prediction count does not match template."
        )

    if len(december_original) != len(december_predictions):
        raise ValueError(
            "December prediction count does not match input."
        )

    # --------------------------------------------------------
    # VALIDATION OUTPUT
    # --------------------------------------------------------

    validation_output = validation_template.copy()

    validation_output["predicted_rate"] = (
        validation_predictions
    )

    validation_output = validation_output[
        ["load_id", "predicted_rate"]
    ]

    # --------------------------------------------------------
    # DECEMBER OUTPUT
    # --------------------------------------------------------

    december_output = december_original.copy()

    december_output["predicted_rate"] = (
        december_predictions
    )

    # --------------------------------------------------------
    # SAVE FILES
    # --------------------------------------------------------

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    validation_output.to_csv(
        VALIDATION_OUTPUT,
        index=False,
    )

    december_output.to_csv(
        DECEMBER_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # VERIFY SAVED FILES
    # --------------------------------------------------------

    saved_validation = pd.read_csv(
        VALIDATION_OUTPUT,
        dtype={"load_id": "string"},
    )

    saved_december = pd.read_csv(
        DECEMBER_OUTPUT,
    )

    if len(saved_validation) != len(validation_predictions):
        raise RuntimeError(
            "Validation output row count mismatch."
        )

    if len(saved_december) != len(december_predictions):
        raise RuntimeError(
            "December output row count mismatch."
        )

    if saved_validation.columns.tolist() != [
        "load_id",
        "predicted_rate",
    ]:
        raise RuntimeError(
            "Invalid validation output columns."
        )

    if not saved_validation["load_id"].equals(
        validation_template["load_id"].reset_index(drop=True)
    ):
        raise RuntimeError(
            "Saved validation load IDs do not match template."
        )

    if not np.allclose(
        saved_validation["predicted_rate"].to_numpy(),
        validation_predictions,
        rtol=1e-9,
        atol=1e-9,
    ):
        raise RuntimeError(
            "Saved validation predictions differ from generated predictions."
        )

    if not np.allclose(
        saved_december["predicted_rate"].to_numpy(),
        december_predictions,
        rtol=1e-9,
        atol=1e-9,
    ):
        raise RuntimeError(
            "Saved December predictions differ from generated predictions."
        )

    for name, df in [
        ("Validation", saved_validation),
        ("December", saved_december),
    ]:

        predictions = df["predicted_rate"].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(predictions).all():
            raise RuntimeError(
                f"{name}: Non-finite predictions detected."
            )

        if (predictions < 0).any():
            raise RuntimeError(
                f"{name}: Negative predictions detected."
            )

    print(f"Validation output: {VALIDATION_OUTPUT}")
    print(f"December output: {DECEMBER_OUTPUT}")

    print("\nVALIDATION PREDICTION SUMMARY")
    print(saved_validation["predicted_rate"].describe())

    print("\nDECEMBER PREDICTION SUMMARY")
    print(saved_december["predicted_rate"].describe())

    print("\nSaved prediction files verified successfully.")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("FINAL LIGHTGBM MODEL TRAINING")
    print("=" * 65)

    print("\nVERIFYING INPUT FILES")

    verify_required_files()

    (
        train_df,
        validation_df,
        december_df,
        validation_template,
        december_original,
    ) = load_datasets()

    validate_datasets(
        train_df,
        validation_df,
        december_df,
        validation_template,
        december_original,
    )

    (
        preprocessor,
        X_train,
        X_validation,
        X_december,
    ) = prepare_features(
        train_df,
        validation_df,
        december_df,
    )

    y_train_log = prepare_target(
        train_df
    )

    model = train_model(
        X_train,
        y_train_log,
    )

    (
        validation_predictions,
        december_predictions,
    ) = generate_predictions(
        model,
        X_validation,
        X_december,
    )

    print("\n[8/8] SAVING MODEL")

    save_model(
        model,
        preprocessor,
        train_df,
    )

    save_predictions(
        validation_template,
        december_original,
        validation_predictions,
        december_predictions,
    )

    print("\n" + "=" * 65)
    print("FINAL TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()