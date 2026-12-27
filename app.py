"""Interactive Streamlit dashboard for Electricity Demand Predictive Modeling & Forecasting."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.forecasting_pipeline import (
    DAILY_MODEL_DISPLAY_NAMES,
    forecast_daily_recursive,
    load_artifacts,
    predict_single_day,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
VIS_DIR = PROJECT_ROOT / "visualizations"

st.set_page_config(
    page_title="Energy Predictive Modeling & Forecasting",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_artifacts() -> dict:
    return load_artifacts(MODELS_DIR)


@st.cache_data
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned = pd.read_csv(DATASET_DIR / "cleaned_energy_daily.csv", parse_dates=["Date"]).set_index("Date")
    monthly = pd.read_csv(DATASET_DIR / "monthly_energy_summary.csv", parse_dates=["Month_End"]).set_index("Month_End")
    preds = pd.read_csv(DATASET_DIR / "daily_test_predictions.csv", parse_dates=["Date"])
    return cleaned, monthly, preds


artifacts = get_artifacts()
cleaned_df, monthly_df, daily_pred_df = get_datasets()
meta = artifacts["metadata"]
audit = meta["cleaning_audit"]

best_daily_row = meta["daily_metrics"][0]
sarima_row = next(r for r in meta["monthly_metrics"] if "SARIMA" in r["Model"])

st.title("⚡ Energy Demand Predictive Modeling & Forecasting")
st.caption(
    "Open Power System Data (OPSD) Germany Historical Electricity & Renewables (2006–2017) | "
    "Regression & Time-Series Forecasting Studio"
)

# Top-level KPI Summary Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    label=f"Best Daily Model ({best_daily_row['Model'].split()[0]})",
    value=f"R² = {best_daily_row['R2']:.4f}",
    delta=f"MAE {best_daily_row['MAE']:.2f} GWh ({best_daily_row['MAPE_Pct']:.2f}%)",
)
k2.metric(
    label="Monthly Time-Series (SARIMA)",
    value=f"R² = {sarima_row['R2']:.4f}",
    delta=f"MAE {sarima_row['MAE']:.2f} GWh (24-mo holdout)",
)
k3.metric(
    label="Cleaned Dataset Coverage",
    value=f"{audit['cleaned_rows']:,} Days",
    delta=f"{audit['date_start']} to {audit['date_end']}",
)
k4.metric(
    label="Weekday vs Weekend Load",
    value=f"{audit['weekday_mean_gwh']:,.0f} GWh",
    delta=f"{audit['weekday_mean_gwh'] - audit['weekend_mean_gwh']:+.0f} GWh above weekend",
)

tab_studio, tab_eval, tab_trends, tab_audit = st.tabs(
    [
        "🔮 Forecast Studio",
        "📊 Model Evaluation",
        "📈 Trend & Seasonality",
        "🧹 Cleaning Audit & Data",
    ]
)

with tab_studio:
    st.subheader("1. Custom Single-Day Scenario Predictor")
    st.write(
        "Enter target calendar date and recent demand lags to compare real-time predictions across "
        "HistGradientBoosting, Random Forest, and Ridge Regression using the exact training feature pipeline."
    )

    col_in1, col_in2, col_in3, col_in4 = st.columns(4)
    with col_in1:
        scenario_date = st.date_input("Target Date", value=dt.date(2018, 1, 10))
        lag_1_val = st.number_input("Yesterday Load (Lag_1, GWh)", min_value=500.0, max_value=2200.0, value=1560.0, step=10.0)
    with col_in2:
        lag_7_val = st.number_input("Last Week Same Day (Lag_7, GWh)", min_value=500.0, max_value=2200.0, value=1540.0, step=10.0)
        lag_14_val = st.number_input("2 Weeks Ago (Lag_14, GWh)", min_value=500.0, max_value=2200.0, value=1480.0, step=10.0)
    with col_in3:
        lag_364_val = st.number_input("52 Weeks Ago (Lag_364, GWh)", min_value=500.0, max_value=2200.0, value=1520.0, step=10.0)
        roll_mean_7_val = st.number_input("7-Day Rolling Mean (GWh)", min_value=500.0, max_value=2200.0, value=1460.0, step=10.0)
    with col_in4:
        roll_std_7_val = st.number_input("7-Day Rolling Std (GWh)", min_value=0.0, max_value=400.0, value=135.0, step=5.0)
        roll_mean_30_val = st.number_input("30-Day Rolling Mean (GWh)", min_value=500.0, max_value=2200.0, value=1430.0, step=10.0)

    if st.button("Predict Daily Consumption", type="primary"):
        scenario_inputs = {
            "Date": scenario_date.isoformat(),
            "Lag_1": lag_1_val,
            "Lag_7": lag_7_val,
            "Lag_14": lag_14_val,
            "Lag_364": lag_364_val,
            "Roll_Mean_7": roll_mean_7_val,
            "Roll_Std_7": roll_std_7_val,
            "Roll_Mean_30": roll_mean_30_val,
        }
        pred_result = predict_single_day(scenario_inputs, artifacts)
        st.success(
            f"**{pred_result['date']} ({pred_result['day_name']})** — "
            f"{pred_result['best_model_name']} Prediction: **{pred_result['best_prediction_gwh']:,.2f} GWh** "
            f"(Historical {pred_result['historical_percentile']:.1f}th percentile)"
        )
        comp_df = pd.DataFrame(
            [
                {"Model": name, "Predicted Consumption (GWh)": val}
                for name, val in pred_result["all_model_predictions"].items()
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("2. Multi-Step Forward Forecasting (Daily Regression & Monthly Time-Series)")
    fcol1, fcol2 = st.columns(2)

    with fcol1:
        daily_horizon = st.slider("Daily Recursive Forecast Horizon (Days from 2018-01-01)", 7, 30, 14)
        selected_daily_name = st.selectbox(
            "Daily Regression Model",
            options=list(DAILY_MODEL_DISPLAY_NAMES.values()),
            index=2,  # HistGradientBoosting Regressor
        )
        selected_daily_key = next(k for k, v in DAILY_MODEL_DISPLAY_NAMES.items() if v == selected_daily_name)
        daily_fc_df = forecast_daily_recursive(
            history_series=cleaned_df["Consumption"],
            model=artifacts[f"daily_{selected_daily_key}_model"],
            horizon_days=daily_horizon,
            feature_list=artifacts["daily_feature_list"],
        )

        fig_d, ax_d = plt.subplots(figsize=(7, 3.8))
        tail_hist = cleaned_df["Consumption"].iloc[-21:]
        ax_d.plot(tail_hist.index, tail_hist.values, color="#1D3557", marker="o", markersize=3, label="Actual (Dec 2017)")
        ax_d.plot(
            daily_fc_df["Date"],
            daily_fc_df["Predicted_Consumption_GWh"],
            color="#E76F51",
            marker="s",
            markersize=4,
            linestyle="--",
            label=f"{selected_daily_name} Forecast",
        )
        ax_d.set_title(f"{daily_horizon}-Day Recursive Daily Forecast")
        ax_d.set_ylabel("Consumption (GWh)")
        ax_d.tick_params(axis="x", rotation=25)
        ax_d.legend(loc="lower left", fontsize=8.5)
        fig_d.tight_layout()
        st.pyplot(fig_d)
        plt.close(fig_d)

        st.download_button(
            label="Download Daily Forecast CSV",
            data=daily_fc_df.to_csv(index=False).encode("utf-8"),
            file_name=f"daily_forecast_{daily_horizon}d.csv",
            mime="text/csv",
        )

    with fcol2:
        monthly_horizon = st.slider("Monthly Forecast Horizon (Months from Jan 2018)", 6, 24, 18)
        sarima_fc = artifacts["monthly_sarima_model"].get_forecast(steps=monthly_horizon)
        sarima_mean = sarima_fc.predicted_mean
        sarima_ci = sarima_fc.conf_int(alpha=0.05)
        hw_mean = artifacts["monthly_hw_model"].forecast(monthly_horizon)

        monthly_fc_df = pd.DataFrame(
            {
                "Month_End": sarima_mean.index.strftime("%Y-%m-%d"),
                "SARIMA_GWh": np.round(sarima_mean.to_numpy(), 2),
                "Lower_95_GWh": np.round(sarima_ci.iloc[:, 0].to_numpy(), 2),
                "Upper_95_GWh": np.round(sarima_ci.iloc[:, 1].to_numpy(), 2),
                "HoltWinters_GWh": np.round(hw_mean.to_numpy(), 2),
            }
        )

        fig_m, ax_m = plt.subplots(figsize=(7, 3.8))
        hist_m = monthly_df["Consumption_Mean"].iloc[-24:]
        ax_m.plot(hist_m.index, hist_m.values, color="#1D3557", linewidth=2.0, label="Actual (2016–2017)")
        ax_m.plot(sarima_mean.index, sarima_mean.values, color="#E76F51", marker="o", markersize=3.5, linestyle="--", label="SARIMA Forecast")
        ax_m.plot(hw_mean.index, hw_mean.values, color="#2A9D8F", linestyle="-.", label="Holt-Winters Forecast")
        ax_m.fill_between(
            sarima_mean.index,
            sarima_ci.iloc[:, 0],
            sarima_ci.iloc[:, 1],
            color="#E76F51",
            alpha=0.18,
            label="95% Confidence Interval",
        )
        ax_m.set_title(f"{monthly_horizon}-Month Classical Time-Series Forecast")
        ax_m.set_ylabel("Mean Daily Load (GWh)")
        ax_m.tick_params(axis="x", rotation=25)
        ax_m.legend(loc="lower left", fontsize=8.5)
        fig_m.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)

        st.download_button(
            label="Download Monthly Forecast CSV",
            data=monthly_fc_df.to_csv(index=False).encode("utf-8"),
            file_name=f"monthly_forecast_{monthly_horizon}m.csv",
            mime="text/csv",
        )

with tab_eval:
    st.subheader("Chronological Holdout Evaluation (2016–2017)")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Daily Regression Holdout (`n = 731 days`)**")
        st.dataframe(pd.DataFrame(meta["daily_metrics"]), width="stretch", hide_index=True)
    with e2:
        st.markdown("**Monthly Time-Series Holdout (`24 months`)**")
        st.dataframe(pd.DataFrame(meta["monthly_metrics"]), width="stretch", hide_index=True)

    adf = meta["adf_stationarity"]
    st.info(
        f"**Augmented Dickey-Fuller (ADF) Stationarity Test (Monthly Consumption):** "
        f"Raw Series `p = {adf['raw_pvalue']:.4f}` (non-stationary at α=0.05) → "
        f"First-Differenced (`d=1`) `p = {adf['diff1_pvalue']:.6f}` (stationary, validating SARIMA differencing)."
    )

    for img_name in [
        "06_daily_model_comparison_metrics.png",
        "07_daily_actual_vs_predicted_holdout.png",
        "08_residual_diagnostics_and_feature_importance.png",
        "09_monthly_timeseries_holdout_comparison.png",
    ]:
        img_path = VIS_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), width="stretch")

with tab_trends:
    st.subheader("Historical Trend, Decomposition & Renewable Energy Growth")
    yr_range = st.slider("Inspect Historical Year Range", 2006, 2017, (2010, 2017))
    filtered = cleaned_df[(cleaned_df["Year"] >= yr_range[0]) & (cleaned_df["Year"] <= yr_range[1])]

    fig_t, ax_t = plt.subplots(figsize=(11, 3.8))
    ax_t.plot(filtered.index, filtered["Consumption"].rolling(30).mean(), color="#1D3557", linewidth=2.0, label="Consumption (30d Mean)")
    if filtered["Wind+Solar"].notna().any():
        ax_t.plot(filtered.index, filtered["Wind+Solar"].rolling(30).mean(), color="#2A9D8F", linewidth=2.0, label="Wind+Solar (30d Mean)")
    ax_t.set_title(f"30-Day Rolling Consumption & Renewable Generation ({yr_range[0]}–{yr_range[1]})")
    ax_t.set_ylabel("GWh / day")
    ax_t.legend(loc="upper left")
    fig_t.tight_layout()
    st.pyplot(fig_t)
    plt.close(fig_t)

    for img_name in [
        "01_daily_consumption_and_renewables_overview.png",
        "02_seasonal_trend_decomposition.png",
        "03_monthly_and_weekday_patterns.png",
        "04_annual_renewable_growth_and_distribution.png",
        "05_correlation_and_autocorrelation_acf_pacf.png",
    ]:
        img_path = VIS_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), width="stretch")

with tab_audit:
    st.subheader("Data Preprocessing & Cleaning Audit")
    audit_rows = [
        ("Raw Records Loaded", audit["raw_rows"], "OPSD Germany Daily CSV (2006-01-01 to 2017-12-31)"),
        ("Continuous Daily Calendar Rows", audit["cleaned_rows"], f"{audit['missing_calendar_days_reindexed']} missing calendar days"),
        ("Invalid / Duplicate Dates Removed", audit["invalid_dates_removed"] + audit["duplicate_rows_removed"], "Strict daily index uniqueness check"),
        ("Wind Pre-2010 Structural Nulls", audit["raw_null_counts"]["Wind"] - audit["post_launch_wind_gaps_interpolated"], "Preserved NaN prior to 2010-01-01 launch"),
        ("Wind Post-2010 Gaps Interpolated", audit["post_launch_wind_gaps_interpolated"], "2011-12-14 & 2014-03-12 time-interpolated"),
        ("Solar Post-2012 Gaps Interpolated", audit["post_launch_solar_gaps_interpolated"], "2013-03-30/31 & 2014-03-29/30 DST gaps"),
        ("Wind+Solar Sum Recomputed (2012+)", audit["post_launch_wind_solar_recomputed"], "Recomputed from cleaned Wind + Solar"),
        ("IQR Outliers Flagged (Retained)", audit["consumption_iqr_outliers_flagged"], ", ".join(audit["consumption_iqr_outlier_dates"])),
    ]
    st.dataframe(
        pd.DataFrame(audit_rows, columns=["Audit Step", "Count", "Details"]),
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Sample Cleaned Daily Dataset (Last 15 Rows)**")
    st.dataframe(cleaned_df.tail(15).reset_index(), width="stretch", hide_index=True)
    st.markdown("**Sample Holdout Test Predictions (Last 15 Rows)**")
    st.dataframe(daily_pred_df.tail(15), width="stretch", hide_index=True)
