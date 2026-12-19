# Freight Rate Prediction

A supervised machine learning project that predicts freight shipping rates from shipment, route, equipment, and date features. The final candidate uses a LightGBM regressor trained on a `log1p`-transformed target.

## Project Overview

The workflow includes data validation, cleaning, feature engineering, leakage-safe preprocessing, chronological evaluation, final model fitting, and prediction-file validation.

## Repository Structure

```text
freight-rate-prediction/
├── predictions/
│   ├── validation_predictions.csv
│   └── december_predictions.csv
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── chronological_evaluation.py
│   └── final_training.py
├── score.py
├── requirements.txt
├── .gitignore
└── README.md
```

Input datasets, intermediate processed data, fitted model artifacts, and generated evaluation outputs are intentionally excluded from version control. The `predictions/` directory contains the final candidate output files.

## Environment Setup

Python 3.11 or newer is recommended for the pinned dependency set.

```bash
git clone https://github.com/sajid-089/freight-rate-prediction.git
cd freight-rate-prediction
python -m pip install -r requirements.txt
```

The dependency versions in `requirements.txt` are pinned to make the Python environment more reproducible.

## Input Data

Place the assessment-provided input files in `data/` using these exact filenames:

```text
data/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

`train_test.csv` contains the 48,000 labeled training records. `validation.csv` contains the 12,000 prediction records. `validation_predictions_template.csv` supplies the required validation `load_id` order. `december_chart_inputs.csv` contains the fixed December scenario inputs used to generate the December candidate predictions.

The `data/` directory is ignored by Git because it contains assessment data and intermediate files. These files must be supplied locally before running the pipeline.

## Run the Pipeline

Run the following commands from the repository root, in order:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/chronological_evaluation.py
python src/final_training.py
```

| Script | Purpose |
|---|---|
| `src/data_cleaning.py` | Validates input columns and values, converts numeric fields, and writes cleaned datasets under `data/processed/`. |
| `src/feature_engineering.py` | Adds date features, route, and missing/negative weight indicators, then writes feature datasets under `data/features/`. |
| `src/chronological_evaluation.py` | Recreates the date-based train, validation, and October holdout split and evaluates the selected LightGBM log-target configuration. |
| `src/final_training.py` | Fits the final preprocessor and LightGBM model on all 48,000 labeled records, then generates the validation and December prediction files. |

## Data Quality and Handling

The training data contains 48,000 records across 14 original columns, dated from January 1 through October 31, 2025. The audit identified:

- 300 missing shipment-weight values.
- 292 negative shipment-weight values (approximately 0.61% of the training records).
- 374 missing `market_index` values.
- No duplicate rows were identified in the audit.

Missing numerical feature values are imputed using medians learned from the training data. Missing categorical values are replaced with `Unknown`, and categorical features are one-hot encoded. The feature engineering step creates `weight_is_missing` and `weight_is_negative` indicators so these data-quality conditions are not silently hidden. Negative weights are flagged, not interpreted as valid physical weights or silently changed to positive values.

No arbitrary outlier removal, target clipping, or sample weighting was introduced without validation evidence supporting that change. The model's final prediction conversion uses `expm1` to return to the original rate scale and enforces non-negative predictions.

## Features and Preprocessing

The final model uses:

- Numerical: distance, weight, month, day of week, day of year, missing-weight indicator, and negative-weight indicator.
- Categorical: pickup, delivery, equipment, and route.

Numerical values are median-imputed. Categorical values are filled with `Unknown` and one-hot encoded with unknown-category handling. During chronological evaluation, the preprocessor is fitted only on the January–July training partition, then applied unchanged to validation and October holdout data. The final submission model is separately refitted on all 48,000 labeled training records after evaluation and model selection.

## Chronological Evaluation

The labeled training records are divided by date, not randomly:

| Partition | Date range | Rows |
|---|---|---:|
| Training | January 1 – July 31, 2025 | 33,718 |
| Validation | August 1 – September 30, 2025 | 9,429 |
| October holdout | October 1 – October 31, 2025 | 4,853 |

The selected LightGBM log-target pipeline achieved the following reported results:

| Metric | Validation | October holdout |
|---|---:|---:|
| MAE | $113.91 | $118.28 |
| RMSE | $616.00 | $648.23 |
| R² | 0.8312 | 0.8202 |

The MAE is the average absolute prediction error, not a guarantee that every prediction is within that amount. The October holdout is a later time period from the same labeled dataset, not an external dataset.

Run `python src/chronological_evaluation.py` to reproduce the split and selected LightGBM evaluation from `data/features/train_features.csv`. The script writes its output to `outputs/chronological_evaluation.json`. It reproduces the selected model evaluation, not the full earlier CatBoost/XGBoost model-search experiment log.

## Model Selection

Baseline regression, LightGBM, CatBoost, and XGBoost were explored. The final choice was LightGBM with a `log1p` target transformation. The log transformation was useful for the positively skewed freight-rate target and improved the reported validation error compared with the raw-target LightGBM run.

CatBoost with a log-transformed target had a marginally lower validation MAE ($113.56 versus $113.91). However, LightGBM log1p had slightly better validation RMSE and R², and its October holdout results were marginally stronger. The final choice was therefore based on the broader validation and later-period holdout evidence, rather than MAE alone.

| Parameter | Value |
|---|---:|
| Estimators | 171 |
| Learning rate | 0.05 |
| Number of leaves | 31 |
| Minimum child samples | 30 |
| L2 regularization | 5 |
| Random state | 42 |
| Target transformation | `log1p` |

## Prediction Files and Scoring

The `predictions/` directory contains:

- `validation_predictions.csv`: exactly 12,000 rows with exactly two columns, `load_id,predicted_rate`. The IDs follow the supplied validation template.
- `december_predictions.csv`: 31 daily predictions with the scenario columns and `predicted_rate`.

The December scenario keeps the route Lexington to Fort Wayne, distance 360 miles, Dry Van equipment, and weight 32,000 lb fixed. Only the date changes from December 1 through December 31, 2025.

Run the provided scorer from the repository root:

```bash
python score.py --predictions predictions/validation_predictions.csv --december-predictions predictions/december_predictions.csv
```

The scorer checks the 12,000 validation rows, IDs, column names, finite positive predictions, and the 31 fixed December scenario rows. It generates `scorer_results/candidate_december.png`. This is a structural validation and chart-generation step. It does not calculate hidden validation accuracy; final validation metrics are calculated by Spotter after submission.

## Limitations

- The model tends to underestimate very high freight rates. For example, a load with an actual rate of approximately $24,294.98 was predicted at around $5,123. This indicates that the model does not fully capture the extreme upper tail of the target distribution.
- The fixed December scenario predictions show an approximately seven-day repeating pattern. This is associated with the day-of-week feature because all other scenario inputs remain fixed. The feature was retained because removing it slightly worsened validation and October holdout results. The repeating pattern should be interpreted as model behavior, not as evidence that real market prices follow that exact weekly cycle.
- The model only learns from the available historical features and cannot account for unobserved market changes or factors absent from the dataset.
- Future performance may differ if routes, capacity, fuel costs, demand, or market conditions shift.

## Potential Improvements

- Evaluate additional time periods as new labeled data becomes available.
- Investigate methods for improving predictions in the high-rate tail without harming ordinary-rate performance.
- Add reliable market, fuel-price, and capacity signals when available.
- Monitor prediction errors and feature distributions after deployment.
