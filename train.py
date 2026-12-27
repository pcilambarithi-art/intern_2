"""End-to-end training script for Predictive Modeling & Time-Series Forecasting.

Executes data cleaning, feature engineering, daily regression benchmarking,
monthly time-series decomposition and SARIMA/Holt-Winters forecasting,
chart generation, and Joblib model export.
"""

from __future__ import annotations

from pathlib import Path

from src.forecasting_pipeline import train_and_export_artifacts
from src.visualizations import generate_eda_plots, generate_modeling_plots


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_csv = project_root / "dataset" / "opsd_germany_daily.csv"
    vis_dir = project_root / "visualizations"

    results = train_and_export_artifacts(
        raw_csv_path=raw_csv,
        project_root=project_root,
    )

    eda_paths = generate_eda_plots(
        cleaned_df=results["cleaned_df"],
        monthly_df=results["monthly_df"],
        decomposition=results["decomposition"],
        out_dir=vis_dir,
    )
    model_paths = generate_modeling_plots(results=results, out_dir=vis_dir)

    print("=== DATA CLEANING AUDIT ===")
    for k, v in results["audit"].items():
        print(f"  {k}: {v}")

    print("\n=== DAILY REGRESSION HOLDOUT METRICS (2016-2017, n=731) ===")
    print(results["daily_metrics_df"].to_string(index=False))

    print("\n=== MONTHLY TIME-SERIES STATIONARITY (ADF TEST) ===")
    adf = results["metadata"]["adf_stationarity"]
    print(f"  Raw Monthly Series   -> statistic={adf['raw_statistic']}, p-value={adf['raw_pvalue']}")
    print(f"  1st-Differenced (d=1)-> statistic={adf['diff1_statistic']}, p-value={adf['diff1_pvalue']}")

    print("\n=== MONTHLY TIME-SERIES HOLDOUT METRICS (2016-2017, 24 Months) ===")
    print(results["monthly_metrics_df"].to_string(index=False))

    print("\n=== TOP 8 DAILY FEATURES (RANDOM FOREST IMPORTANCE) ===")
    print(results["rf_importances"].head(8).to_string(index=False))

    print(f"\nSaved {len(eda_paths) + len(model_paths)} visualizations to {vis_dir}")
    print(f"Saved Joblib models and metadata to {project_root / 'models'}")


if __name__ == "__main__":
    main()
