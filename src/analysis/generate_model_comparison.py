from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "model_comparison.png"


def load_results():
    baseline = pd.read_csv(EVALUATION_DIR / "baseline_results.csv")
    lightgbm = pd.read_csv(EVALUATION_DIR / "lightgbm_log_results.csv")
    catboost = pd.read_csv(EVALUATION_DIR / "catboost_log_results.csv")
    xgboost = pd.read_csv(EVALUATION_DIR / "xgboost_results.csv")
    october = pd.read_csv(EVALUATION_DIR / "october_model_comparison.csv")

    validation = [
        {
            "Model": "Baseline",
            "MAE": float(
                baseline.loc[
                    baseline["Dataset"] == "Validation", "MAE"
                ].iloc[0]
            ),
            "RMSE": float(
                baseline.loc[
                    baseline["Dataset"] == "Validation", "RMSE"
                ].iloc[0]
            ),
            "R2": float(
                baseline.loc[
                    baseline["Dataset"] == "Validation", "R2"
                ].iloc[0]
            ),
        },
        {
            "Model": "LightGBM Log",
            "MAE": float(lightgbm.iloc[0]["MAE"]),
            "RMSE": float(lightgbm.iloc[0]["RMSE"]),
            "R2": float(lightgbm.iloc[0]["R2"]),
        },
        {
            "Model": "CatBoost Log",
            "MAE": float(catboost.iloc[0]["MAE"]),
            "RMSE": float(catboost.iloc[0]["RMSE"]),
            "R2": float(catboost.iloc[0]["R2"]),
        },
        {
            "Model": "XGBoost",
            "MAE": float(xgboost.iloc[0]["MAE"]),
            "RMSE": float(xgboost.iloc[0]["RMSE"]),
            "R2": float(xgboost.iloc[0]["R2"]),
        },
    ]

    holdout = [
        {
            "Model": "Baseline",
            "MAE": float(
                baseline.loc[
                    baseline["Dataset"] == "Holdout", "MAE"
                ].iloc[0]
            ),
            "RMSE": float(
                baseline.loc[
                    baseline["Dataset"] == "Holdout", "RMSE"
                ].iloc[0]
            ),
            "R2": float(
                baseline.loc[
                    baseline["Dataset"] == "Holdout", "R2"
                ].iloc[0]
            ),
        }
    ]

    for _, row in october.iterrows():
        holdout.append(
            {
                "Model": str(row["model"]),
                "MAE": float(row["MAE"]),
                "RMSE": float(row["RMSE"]),
                "R2": float(row["R2"]),
            }
        )

    return pd.DataFrame(validation), pd.DataFrame(holdout)


def create_chart():
    validation, holdout = load_results()

    datasets = {
        "Validation": validation,
        "October Holdout": holdout,
    }

    metrics = [
        ("MAE", "Mean Absolute Error (Lower is Better)"),
        ("RMSE", "Root Mean Squared Error (Lower is Better)"),
        ("R2", "R² Score (Higher is Better)"),
    ]

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(15, 13),
    )

    fig.suptitle(
        "Freight Rate Prediction | Model Performance Comparison",
        fontsize=19,
        fontweight="bold",
        y=0.98,
    )

    for column, (dataset_name, data) in enumerate(datasets.items()):

        for row_index, (metric, title) in enumerate(metrics):

            ax = axes[row_index, column]

            ordered = data.sort_values(
                metric,
                ascending=(metric != "R2"),
            )

            bars = ax.barh(
                ordered["Model"],
                ordered[metric],
            )

            ax.set_title(
                title if row_index == 0 else metric,
                fontsize=11,
                fontweight="bold",
                pad=10,
            )

            ax.set_xlabel(metric)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            ax.set_axisbelow(True)

            for bar, value in zip(bars, ordered[metric]):
                ax.text(
                    bar.get_width(),
                    bar.get_y() + bar.get_height() / 2,
                    f"  {value:.3f}",
                    va="center",
                    fontsize=9,
                )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if row_index == 0:
                ax.set_ylabel(dataset_name, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(
        OUTPUT_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("=" * 65)
    print("MODEL COMPARISON CHART GENERATED")
    print("=" * 65)
    print(f"Output: {OUTPUT_FILE}")
    print()
    print("VALIDATION RESULTS")
    print(validation.to_string(index=False))
    print()
    print("OCTOBER HOLDOUT RESULTS")
    print(holdout.to_string(index=False))


if __name__ == "__main__":
    create_chart()