"""Automated verification tests for preprocessing, feature order, models, forecasts, and Streamlit app."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting_pipeline import (
    DAILY_MODEL_FEATURES,
    compute_regression_metrics,
    forecast_daily_recursive,
    load_and_clean_daily_data,
    load_artifacts,
    predict_single_day,
)


def test_artifacts_and_feature_order() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")
    assert artifacts["daily_feature_list"] == DAILY_MODEL_FEATURES, (
        f"Feature order mismatch: {artifacts['daily_feature_list']} != {DAILY_MODEL_FEATURES}"
    )
    assert len(artifacts["metadata"]["daily_metrics"]) == 4
    assert len(artifacts["metadata"]["monthly_metrics"]) == 4
    print("[PASS] Verified exported Joblib artifacts, metadata, and exact 19-feature ordering.")


def test_cleaning_audit_and_continuity() -> None:
    cleaned_df, audit = load_and_clean_daily_data(PROJECT_ROOT / "dataset" / "opsd_germany_daily.csv")
    assert audit["raw_rows"] == 4383
    assert audit["cleaned_rows"] == 4383
    assert audit["missing_calendar_days_reindexed"] == 0
    assert cleaned_df["Consumption"].isna().sum() == 0
    assert cleaned_df.loc["2010-01-01":, "Wind"].isna().sum() == 0
    assert cleaned_df.loc["2012-01-01":, "Solar"].isna().sum() == 0
    assert cleaned_df.loc["2012-01-01":, "Wind+Solar"].isna().sum() == 0
    diff = (
        cleaned_df.loc["2012-01-01":, "Wind"]
        + cleaned_df.loc["2012-01-01":, "Solar"]
        - cleaned_df.loc["2012-01-01":, "Wind+Solar"]
    ).abs().max()
    assert diff < 1e-9, f"Wind+Solar consistency error: {diff}"
    print("[PASS] Verified continuous 4,383-day grid, post-launch gap imputation, and Wind+Solar arithmetic.")


def test_single_day_prediction_order_invariance() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")

    samples = [
        {
            "label": "Winter Peak Weekday (Wed Jan 2018)",
            "inputs": {
                "Date": "2018-01-10",
                "Lag_1": 1595.0,
                "Lag_7": 1536.0,
                "Lag_14": 1295.0,
                "Lag_364": 1580.0,
                "Roll_Mean_7": 1480.0,
                "Roll_Std_7": 125.0,
                "Roll_Mean_30": 1440.0,
            },
        },
        {
            "label": "Summer Weekend Trough (Sun Jul 2018)",
            "inputs": {
                "Date": "2018-07-15",
                "Lag_1": 1160.0,
                "Lag_7": 1060.0,
                "Lag_14": 1075.0,
                "Lag_364": 1065.0,
                "Roll_Mean_7": 1250.0,
                "Roll_Std_7": 110.0,
                "Roll_Mean_30": 1265.0,
            },
        },
    ]

    preds = []
    for s in samples:
        res_a = predict_single_day(s["inputs"], artifacts)
        reversed_inputs = dict(reversed(list(s["inputs"].items())))
        res_b = predict_single_day(reversed_inputs, artifacts)
        assert res_a["best_prediction_gwh"] == res_b["best_prediction_gwh"]
        assert res_a["all_model_predictions"] == res_b["all_model_predictions"]
        preds.append(res_a["best_prediction_gwh"])
        print(
            f"[PASS] {s['label']} -> {res_a['best_prediction_gwh']:.2f} GWh "
            f"({res_a['historical_percentile']:.1f}th pct)"
        )

    assert preds[0] > preds[1], "Winter weekday prediction must exceed summer weekend prediction!"


def test_holdout_metrics_and_future_forecast_consistency() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")
    meta = artifacts["metadata"]

    pred_df = pd.read_csv(PROJECT_ROOT / "dataset" / "daily_test_predictions.csv")
    assert len(pred_df) == meta["daily_test_rows"] == 731

    hgbr_metrics = compute_regression_metrics(
        pred_df["Actual_Consumption"], pred_df["Pred_HistGradientBoosting"]
    )
    meta_hgbr = next(m for m in meta["daily_metrics"] if m["Model"] == "HistGradientBoosting Regressor")
    assert hgbr_metrics["MAE"] == meta_hgbr["MAE"]
    assert hgbr_metrics["R2"] == meta_hgbr["R2"]

    cleaned_df = pd.read_csv(PROJECT_ROOT / "dataset" / "cleaned_energy_daily.csv", parse_dates=["Date"]).set_index("Date")
    future_csv = pd.read_csv(PROJECT_ROOT / "dataset" / "future_forecasts.csv")

    fc_14d_live = forecast_daily_recursive(
        history_series=cleaned_df["Consumption"],
        model=artifacts["daily_hgbr_model"],
        horizon_days=14,
        feature_list=artifacts["daily_feature_list"],
    )
    fc_14d_csv = future_csv[future_csv["Forecast_Type"] == "Daily_14d"].reset_index(drop=True)
    assert np.allclose(fc_14d_live["Predicted_Consumption_GWh"], fc_14d_csv["Daily_HGBR_Forecast_GWh"], atol=1e-6)

    fc_24m_live = artifacts["monthly_sarima_model"].get_forecast(steps=24).predicted_mean.to_numpy()
    fc_24m_csv = future_csv[future_csv["Forecast_Type"] == "Monthly"]["SARIMA_Forecast_GWh"].to_numpy()
    assert np.allclose(fc_24m_live, fc_24m_csv, atol=0.02)
    print("[PASS] Verified holdout evaluation consistency and exact 14-day + 24-month forecast reproducibility.")


def test_streamlit_app_renders_and_predicts() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit raised exception: {at.exception}"
    assert len(at.title) >= 1 and "Energy Demand Predictive Modeling" in at.title[0].value
    assert len(at.metric) == 4

    # Trigger custom single-day prediction button on tab 1
    at.number_input[0].set_value(1580.0)
    at.number_input[1].set_value(1550.0)
    at.button[0].click().run()
    assert not at.exception, f"Streamlit raised exception after submit: {at.exception}"
    assert len(at.success) == 1
    assert "GWh" in at.success[0].value
    print("[PASS] Streamlit AppTest rendering and live scenario prediction verified with 0 exceptions.")


if __name__ == "__main__":
    test_artifacts_and_feature_order()
    test_cleaning_audit_and_continuity()
    test_single_day_prediction_order_invariance()
    test_holdout_metrics_and_future_forecast_consistency()
    test_streamlit_app_renders_and_predicts()
    print("\nAll verification checks passed!")
