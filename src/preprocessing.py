from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# FEATURE CONFIGURATION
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

MODEL_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor() -> ColumnTransformer:
    """
    Create a preprocessing pipeline for freight rate prediction.

    Numeric:
        Median imputation.

    Categorical:
        Constant imputation with 'Unknown'.
        One-hot encoding with unknown category handling.

    The returned preprocessor must be fitted only on
    training data.
    """

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=float,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )

    return preprocessor


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_features(
    df,
    dataset_name: str = "dataset",
) -> None:
    """
    Ensure that all required model features are available.
    """

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"{dataset_name}: Missing model features: "
            f"{missing_features}"
        )

    if df.empty:
        raise ValueError(
            f"{dataset_name}: Empty dataset received."
        )


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_model_features(
    df,
    dataset_name: str = "dataset",
):
    """
    Select model features in a consistent column order.
    """

    validate_features(
        df,
        dataset_name,
    )

    return df[MODEL_FEATURES].copy()


# ============================================================
# TRANSFORMATION
# ============================================================

def fit_transform_training_data(
    preprocessor: ColumnTransformer,
    train_df,
):
    """
    Fit preprocessing on training data and transform it.
    """

    X_train = select_model_features(
        train_df,
        "training data",
    )

    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    return X_train_transformed


def transform_new_data(
    preprocessor: ColumnTransformer,
    df,
    dataset_name: str = "dataset",
):
    """
    Transform validation or prediction data using
    an already fitted preprocessor.
    """

    X = select_model_features(
        df,
        dataset_name,
    )

    return preprocessor.transform(X)