# Freight Rate Prediction

A machine learning pipeline that predicts freight shipping rates from historical shipment, route, equipment, and time-based data.

## Overview

This is a supervised regression project built around a **LightGBM Regressor**. Freight rates are positively skewed, so the model is trained on a log-transformed target.

The pipeline covers data validation, feature engineering, preprocessing, model training, evaluation, and prediction generation.

## Highlights

- Data quality checks and cleaning
- Exploratory data analysis
- Route-based and temporal feature engineering
- Indicators for missing and negative weights
- Leakage-safe preprocessing
- Chronological model evaluation
- Automated prediction generation
- Saved model and metadata

## Tech Stack

| Purpose | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Preprocessing | Scikit-learn |
| Modeling | LightGBM |
| Model serialization | Joblib |
| Visualization | Matplotlib |

## Project Structure

```text
freight-rate-prediction/
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   └── final_training.py
│
├── results/
│   ├── actual_vs_predicted.png
│   ├── error_vs_distance.png
│   ├── model_comparison.png
│   └── residual_distribution.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

> Datasets and generated model artifacts are kept locally and are not included in the public repository.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pip

### Installation

```bash
git clone <your-repository-url>
cd freight-rate-prediction
python -m pip install -r requirements.txt
```

### Data Setup

Create a `data/` directory and add the input files:

```text
data/
├── train-test.csv
├── validation.csv
├── validation-predictions-template.csv
└── december-chart-inputs.csv
```

## Usage

Run the scripts in this order:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/final_training.py
```

| Step | Script | What it does |
|---|---|---|
| 1 | `data_cleaning.py` | Validates datasets, checks missing and invalid values, and creates cleaned data |
| 2 | `feature_engineering.py` | Builds route, date, and weight indicator features |
| 3 | `final_training.py` | Checks dataset consistency, fits preprocessing, trains the model, generates validation and December predictions, and saves the model and metadata |

## Features

| Type | Features |
|---|---|
| Numerical | Distance, weight, month, day of week, day of year, missing weight indicator, negative weight indicator |
| Categorical | Pickup location, delivery location, equipment type, route |

### Preprocessing

- Missing numerical values are filled with the median.
- Missing categorical values are filled with a constant.
- Categorical features are one-hot encoded.
- Unseen categories are handled with `handle_unknown="ignore"`.
- All transformations are fitted on training data only, to prevent data leakage.

## Model

Baseline regression, LightGBM, CatBoost, and XGBoost were explored. **LightGBM with a `log1p` target** was selected for the final pipeline.

| Parameter | Value |
|---|---:|
| Estimators | 171 |
| Learning rate | 0.05 |
| Number of leaves | 31 |
| Minimum child samples | 30 |
| L2 regularization | 5 |
| Random state | 42 |

Predictions are converted back to the original scale with `expm1` and clipped to non-negative values.

## Evaluation

The data was split chronologically, so the model is assessed on later time periods.

| Split | Period (2025) | Rows |
|---|---|---:|
| Training | January–July | 33,718 |
| Validation | August–September | 9,429 |
| Holdout | October | 4,853 |

| Metric | Validation | October Holdout |
|---|---:|---:|
| MAE | 113.91 | 118.28 |
| RMSE | 616.00 | 648.23 |
| R² | 0.8312 | 0.8202 |

> These results come from chronological evaluation experiments and do not represent performance on an unseen external test set.

## Results

### Actual vs Predicted

![Actual vs Predicted](results/actual_vs_predicted.png)

### Residual Distribution

![Residual Distribution](results/residual_distribution.png)

### Prediction Error vs Distance

![Prediction Error vs Distance](results/error_vs_distance.png)

### Model Comparison

![Model Comparison](results/model_comparison.png)

## Reproducibility

Each pipeline stage lives in its own module, the random state is fixed, and transformations are fitted only on training data.

## Limitations

- Prediction quality depends on the available historical data.
- Missing or invalid shipment information can reduce reliability.
- The model has no knowledge of market conditions beyond its input features.
- Performance on future data may differ from these results.

## Future Improvements

- Add market and fuel-price indicators.
- Explore richer route-level features.
- Monitor prediction errors as new data arrives.
- Evaluate on additional time periods.