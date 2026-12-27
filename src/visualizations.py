"""Visualization generator for OPSD Germany Energy Trend Analysis & Forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.9,
    }
)

PALETTE = {
    "navy": "#1D3557",
    "teal": "#2A9D8F",
    "amber": "#E9C46A",
    "orange": "#F4A261",
    "coral": "#E76F51",
    "slate": "#457B9D",
    "gray": "#6C757D",
}


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_eda_plots(
    cleaned_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    decomposition: Any,
    out_dir: str | Path,
) -> list[Path]:
    """Generate 5 exploratory, decomposition, and statistical diagnostic charts."""
    vis_dir = Path(out_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Daily Consumption & Renewable Generation Timeline
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    axes[0].plot(
        cleaned_df.index,
        cleaned_df["Consumption"],
        color=PALETTE["slate"],
        alpha=0.35,
        linewidth=0.7,
        label="Daily Consumption (GWh)",
    )
    axes[0].plot(
        cleaned_df.index,
        cleaned_df["Consumption"].rolling(30).mean(),
        color=PALETTE["navy"],
        linewidth=2.0,
        label="30-Day Rolling Mean",
    )
    outliers = cleaned_df[cleaned_df["Is_IQR_Outlier"] == 1]
    if not outliers.empty:
        axes[0].scatter(
            outliers.index,
            outliers["Consumption"],
            color=PALETTE["coral"],
            s=45,
            zorder=5,
            label="IQR Holiday Troughs (Easter/Pentecost 2009)",
        )
    axes[0].set_title("Germany Daily Electricity Consumption (2006-2017) & 30-Day Trend")
    axes[0].set_ylabel("Consumption (GWh)")
    axes[0].legend(loc="upper right")

    axes[1].plot(
        cleaned_df.index,
        cleaned_df["Wind"].rolling(30).mean(),
        color=PALETTE["teal"],
        linewidth=1.8,
        label="Wind 30-Day Mean (2010+)",
    )
    axes[1].plot(
        cleaned_df.index,
        cleaned_df["Solar"].rolling(30).mean(),
        color=PALETTE["orange"],
        linewidth=1.8,
        label="Solar 30-Day Mean (2012+)",
    )
    axes[1].set_title("Renewable Generation Expansion (30-Day Rolling Averages)")
    axes[1].set_ylabel("Generation (GWh)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper left")
    saved.append(_save_fig(fig, vis_dir / "01_daily_consumption_and_renewables_overview.png"))

    # 2. Additive Seasonal-Trend Decomposition (Monthly)
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    components = [
        (decomposition.observed, "Observed Monthly Mean (GWh)", PALETTE["navy"]),
        (decomposition.trend, "Long-Term Trend Component", PALETTE["teal"]),
        (decomposition.seasonal, "Annual Seasonal Cycle (12-Month)", PALETTE["orange"]),
        (decomposition.resid, "Irregular / Residual Component", PALETTE["coral"]),
    ]
    for ax, (series, title, color) in zip(axes, components):
        ax.plot(series.index, series.values, color=color, linewidth=1.8)
        ax.set_ylabel("GWh")
        ax.set_title(title, fontsize=11)
        if "Residual" in title:
            ax.axhline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=1.0)
    axes[-1].set_xlabel("Month")
    fig.suptitle("Seasonal-Trend Decomposition of Monthly Electricity Consumption (2006-2017)", fontsize=14, fontweight="bold", y=1.01)
    saved.append(_save_fig(fig, vis_dir / "02_seasonal_trend_decomposition.png"))

    # 3. Monthly & Day-of-Week Seasonality Boxplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    month_order = list(range(1, 13))
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    sns.boxplot(
        data=cleaned_df,
        x="Month",
        y="Consumption",
        order=month_order,
        color=PALETTE["slate"],
        ax=axes[0],
        fliersize=2.5,
    )
    axes[0].set_xticks(range(len(month_labels)))
    axes[0].set_xticklabels(month_labels)
    axes[0].set_title("Annual Seasonality: Consumption by Month")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Daily Consumption (GWh)")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_palette = [PALETTE["navy"] if d not in ("Saturday", "Sunday") else PALETTE["coral"] for d in day_order]
    sns.boxplot(
        data=cleaned_df,
        x="Day_Name",
        y="Consumption",
        hue="Day_Name",
        order=day_order,
        hue_order=day_order,
        palette=day_palette,
        legend=False,
        ax=axes[1],
        fliersize=2.5,
    )
    axes[1].set_xticks(range(len(day_order)))
    axes[1].set_xticklabels([d[:3] for d in day_order])
    axes[1].set_title("Weekly Cycle: Weekday Industrial Load vs Weekend Drop")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Daily Consumption (GWh)")
    saved.append(_save_fig(fig, vis_dir / "03_monthly_and_weekday_patterns.png"))

    # 4. Annual Renewable Growth & Bimodal Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    annual_2012 = (
        cleaned_df.loc["2012-01-01":]
        .groupby("Year")[["Wind", "Solar", "Net_Load_GWh", "Renewable_Share_Pct"]]
        .mean()
        .reset_index()
    )
    axes[0].bar(annual_2012["Year"], annual_2012["Wind"], color=PALETTE["teal"], label="Wind Avg (GWh/day)")
    axes[0].bar(
        annual_2012["Year"],
        annual_2012["Solar"],
        bottom=annual_2012["Wind"],
        color=PALETTE["amber"],
        label="Solar Avg (GWh/day)",
    )
    ax_twin = axes[0].twinx()
    ax_twin.plot(
        annual_2012["Year"],
        annual_2012["Renewable_Share_Pct"],
        color=PALETTE["coral"],
        marker="o",
        linewidth=2.3,
        label="Renewable Share (%)",
    )
    axes[0].set_title("Wind & Solar Growth and Grid Share (2012-2017)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Mean Daily Generation (GWh)")
    ax_twin.set_ylabel("Share of Consumption (%)")
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    sns.histplot(
        data=cleaned_df,
        x="Consumption",
        hue="Is_Weekend",
        kde=True,
        bins=35,
        palette={0: PALETTE["navy"], 1: PALETTE["coral"]},
        alpha=0.55,
        ax=axes[1],
    )
    axes[1].set_title("Consumption Distribution: Bimodal Weekday vs Weekend Regimes")
    axes[1].set_xlabel("Daily Consumption (GWh)")
    axes[1].set_ylabel("Days")
    handles, _ = axes[1].get_legend_handles_labels()
    if len(handles) == 2:
        axes[1].legend(handles, ["Weekday (Mon-Fri)", "Weekend (Sat-Sun)"], title="Day Type")
    saved.append(_save_fig(fig, vis_dir / "04_annual_renewable_growth_and_distribution.png"))

    # 5. Correlation Heatmap + Monthly Differenced ACF / PACF
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])
    ax_heat = fig.add_subplot(gs[:, 0])
    ax_acf = fig.add_subplot(gs[0, 1])
    ax_pacf = fig.add_subplot(gs[1, 1])

    corr_df = cleaned_df.loc["2012-01-01":, ["Consumption", "Wind", "Solar", "Wind+Solar", "Net_Load_GWh", "Is_Weekend", "Month"]].corr()
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax_heat)
    ax_heat.set_title("Feature Correlation Matrix (2012-2017 Complete Telemetry)")

    diff_series = monthly_df["Consumption_Mean"].diff().dropna()
    plot_acf(diff_series, lags=24, ax=ax_acf, color=PALETTE["navy"])
    ax_acf.set_title("ACF of First-Differenced Monthly Consumption")
    plot_pacf(diff_series, lags=24, method="ywm", ax=ax_pacf, color=PALETTE["teal"])
    ax_pacf.set_title("PACF of First-Differenced Monthly Consumption")
    saved.append(_save_fig(fig, vis_dir / "05_correlation_and_autocorrelation_acf_pacf.png"))

    return saved


def generate_modeling_plots(
    results: dict[str, Any],
    out_dir: str | Path,
) -> list[Path]:
    """Generate 5 evaluation, residual diagnostic, and forecasting charts."""
    vis_dir = Path(out_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    daily_metrics = results["daily_metrics_df"]
    pred_df = results["daily_pred_table"].copy()
    pred_df["Date"] = pd.to_datetime(pred_df["Date"])
    rf_imp = results["rf_importances"].head(12).iloc[::-1]

    # 6. Daily Model Comparison Metrics (MAE, RMSE, MAPE, R2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    models_ord = daily_metrics["Model"].tolist()
    colors = [PALETTE["teal"] if i == 0 else PALETTE["slate"] if i < 3 else PALETTE["gray"] for i in range(len(models_ord))]

    axes[0].barh(models_ord[::-1], daily_metrics["MAE"].tolist()[::-1], color=colors[::-1])
    axes[0].set_title("Daily Holdout MAE (Lower = Better)")
    axes[0].set_xlabel("MAE (GWh)")
    axes[0].set_xlim(0, daily_metrics["MAE"].max() * 1.18)
    for idx, val in enumerate(daily_metrics["MAE"].tolist()[::-1]):
        axes[0].text(val + 0.8, idx, f"{val:.2f}", va="center", fontsize=9.5)

    axes[1].barh(models_ord[::-1], daily_metrics["RMSE"].tolist()[::-1], color=colors[::-1])
    axes[1].set_title("Daily Holdout RMSE (Lower = Better)")
    axes[1].set_xlabel("RMSE (GWh)")
    axes[1].set_xlim(0, daily_metrics["RMSE"].max() * 1.18)
    axes[1].set_yticklabels([])
    for idx, val in enumerate(daily_metrics["RMSE"].tolist()[::-1]):
        axes[1].text(val + 1.2, idx, f"{val:.2f}", va="center", fontsize=9.5)

    axes[2].barh(models_ord[::-1], daily_metrics["R2"].tolist()[::-1], color=colors[::-1])
    axes[2].set_title("Daily Holdout R² Score (Higher = Better)")
    axes[2].set_xlabel("R²")
    axes[2].set_xlim(0.0, 1.12)
    axes[2].set_yticklabels([])
    for idx, val in enumerate(daily_metrics["R2"].tolist()[::-1]):
        axes[2].text(val + 0.015, idx, f"{val:.4f}", va="center", fontsize=9.5)

    fig.suptitle("Chronological Holdout Evaluation (2016-2017, n=731 Days): Daily Regression Models", fontsize=14, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, vis_dir / "06_daily_model_comparison_metrics.png"))

    # 7. Daily Actual vs Predicted (2-Year Holdout + 60-Day Zoom)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    axes[0].plot(pred_df["Date"], pred_df["Actual_Consumption"], color=PALETTE["navy"], linewidth=1.2, alpha=0.85, label="Actual Consumption")
    axes[0].plot(pred_df["Date"], pred_df["Pred_HistGradientBoosting"], color=PALETTE["coral"], linewidth=1.1, alpha=0.85, linestyle="--", label="HistGradientBoosting Predicted")
    axes[0].set_title("2016-2017 Holdout Actual vs. Predicted Daily Consumption (Full 2-Year View)")
    axes[0].set_ylabel("Consumption (GWh)")
    axes[0].legend(loc="upper right")

    zoom = pred_df[(pred_df["Date"] >= "2017-10-01") & (pred_df["Date"] <= "2017-11-30")]
    axes[1].plot(zoom["Date"], zoom["Actual_Consumption"], color=PALETTE["navy"], marker="o", markersize=3.5, linewidth=1.8, label="Actual")
    axes[1].plot(zoom["Date"], zoom["Pred_HistGradientBoosting"], color=PALETTE["coral"], marker="x", markersize=4, linewidth=1.6, linestyle="--", label="HistGradientBoosting")
    axes[1].plot(zoom["Date"], zoom["Pred_Ridge"], color=PALETTE["teal"], linewidth=1.2, alpha=0.8, linestyle=":", label="Ridge Regression")
    axes[1].set_title("Zoomed 60-Day Window (Oct-Nov 2017): Weekly Rhythm & Peak Tracking")
    axes[1].set_ylabel("Consumption (GWh)")
    axes[1].set_xlabel("Date")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].legend(loc="upper left")
    saved.append(_save_fig(fig, vis_dir / "07_daily_actual_vs_predicted_holdout.png"))

    # 8. Residual Diagnostics & Feature Importances
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2)
    ax_res_time = fig.add_subplot(gs[0, 0])
    ax_res_hist = fig.add_subplot(gs[1, 0])
    ax_imp = fig.add_subplot(gs[:, 1])

    residuals = pred_df["Residual_Best"]
    ax_res_time.scatter(pred_df["Date"], residuals, color=PALETTE["slate"], alpha=0.45, s=14)
    ax_res_time.axhline(0.0, color=PALETTE["coral"], linestyle="--", linewidth=1.4)
    ax_res_time.set_title("Holdout Prediction Residuals Over Time (Actual - Predicted)")
    ax_res_time.set_ylabel("Residual (GWh)")

    sns.histplot(residuals, bins=35, kde=True, color=PALETTE["teal"], ax=ax_res_hist)
    ax_res_hist.axvline(0.0, color=PALETTE["coral"], linestyle="--", linewidth=1.3)
    ax_res_hist.set_title(f"Residual Error Distribution (Mean={residuals.mean():.2f}, Std={residuals.std():.2f} GWh)")
    ax_res_hist.set_xlabel("Residual Error (GWh)")

    ax_imp.barh(rf_imp["Feature"], rf_imp["RF_Importance"], color=PALETTE["navy"])
    ax_imp.set_title("Top 12 Predictive Features (Random Forest Importance)")
    ax_imp.set_xlabel("Relative Importance")
    for idx, val in enumerate(rf_imp["RF_Importance"]):
        ax_imp.text(val + 0.005, idx, f"{val:.3f}", va="center", fontsize=8.5)
    saved.append(_save_fig(fig, vis_dir / "08_residual_diagnostics_and_feature_importance.png"))

    # 9. Monthly Time-Series Holdout Comparison (2016-2017)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.55, 1.0]})
    tr_m = results["monthly_train"].loc["2013-01-01":]
    te_m = results["monthly_test"]
    preds_m = results["monthly_holdout_preds"]
    ci_m = results["monthly_holdout_ci"]

    axes[0].plot(tr_m.index, tr_m.values, color=PALETTE["gray"], linewidth=1.6, label="Historical Train (2013-2015)")
    axes[0].plot(te_m.index, te_m.values, color=PALETTE["navy"], marker="o", linewidth=2.2, label="Actual Monthly Mean (2016-2017)")
    axes[0].plot(te_m.index, preds_m["SARIMA(0,1,1)(0,1,1,12)"], color=PALETTE["coral"], marker="s", linewidth=2.0, linestyle="--", label="SARIMA(0,1,1)(0,1,1,12)")
    axes[0].plot(te_m.index, preds_m["Holt-Winters Exponential Smoothing"], color=PALETTE["teal"], linewidth=1.8, linestyle="-.", label="Holt-Winters")
    axes[0].plot(te_m.index, preds_m["Trend + Fourier Ridge"], color=PALETTE["orange"], linewidth=1.5, linestyle=":", label="Trend + Fourier Ridge")
    axes[0].fill_between(
        te_m.index,
        ci_m.iloc[:, 0],
        ci_m.iloc[:, 1],
        color=PALETTE["coral"],
        alpha=0.14,
        label="SARIMA 95% Interval",
    )
    axes[0].set_title("24-Month Open-Loop Forecast Evaluation (2016-2017)")
    axes[0].set_ylabel("Monthly Mean Consumption (GWh/day)")
    axes[0].set_xlabel("Month")
    axes[0].legend(loc="lower left", fontsize=8.5)

    mm = results["monthly_metrics_df"]
    m_names = mm["Model"].tolist()[::-1]
    m_r2 = mm["R2"].tolist()[::-1]
    m_mae = mm["MAE"].tolist()[::-1]
    bar_colors = [PALETTE["coral"] if "SARIMA" in n else PALETTE["teal"] if "Holt" in n else PALETTE["navy"] if "Naive" in n else PALETTE["orange"] for n in m_names]
    axes[1].barh(m_names, m_r2, color=bar_colors)
    axes[1].set_xlim(0.0, 1.05)
    axes[1].set_title("Monthly Holdout R² & MAE Comparison")
    axes[1].set_xlabel("R² Score")
    for idx, (r2v, maev) in enumerate(zip(m_r2, m_mae)):
        axes[1].text(r2v + 0.015, idx, f"R²={r2v:.3f}\n(MAE={maev:.1f})", va="center", fontsize=8.5)
    saved.append(_save_fig(fig, vis_dir / "09_monthly_timeseries_holdout_comparison.png"))

    # 10. Forward Future Forecasts: 24-Month Monthly (2018-2019) & 14-Day Daily (Jan 2018)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    hist_m = results["monthly_df"]["Consumption_Mean"].loc["2015-01-01":]
    fm = results["future_monthly_df"].copy()
    fm["Date"] = pd.to_datetime(fm["Date"])

    axes[0].plot(hist_m.index, hist_m.values, color=PALETTE["navy"], linewidth=2.0, label="Observed (2015-2017)")
    axes[0].plot(fm["Date"], fm["SARIMA_Forecast_GWh"], color=PALETTE["coral"], marker="o", markersize=4, linewidth=2.0, linestyle="--", label="SARIMA 24-Month Forecast (2018-2019)")
    axes[0].plot(fm["Date"], fm["HoltWinters_Forecast_GWh"], color=PALETTE["teal"], linewidth=1.8, linestyle="-.", label="Holt-Winters 24-Month Forecast")
    axes[0].fill_between(
        fm["Date"],
        fm["SARIMA_Lower_95"],
        fm["SARIMA_Upper_95"],
        color=PALETTE["coral"],
        alpha=0.18,
        label="95% Confidence Interval",
    )
    axes[0].set_title("24-Month Forward Consumption Forecast (2018-2019)")
    axes[0].set_ylabel("Monthly Mean Consumption (GWh/day)")
    axes[0].set_xlabel("Month")
    axes[0].legend(loc="lower left", fontsize=8.5)

    tail_d = results["cleaned_df"]["Consumption"].loc["2017-12-01":]
    fd = results["future_daily_df"].copy()
    fd["Date"] = pd.to_datetime(fd["Date"])
    axes[1].plot(tail_d.index, tail_d.values, color=PALETTE["navy"], marker="o", markersize=3, linewidth=1.8, label="Actual Dec 2017")
    axes[1].plot(fd["Date"], fd["Predicted_Consumption_GWh"], color=PALETTE["coral"], marker="s", markersize=4.5, linewidth=2.0, linestyle="--", label="Recursive HGBR Forecast (Jan 1-14, 2018)")
    axes[1].axvline(pd.Timestamp("2017-12-31"), color=PALETTE["gray"], linestyle=":", linewidth=1.2)
    axes[1].set_title("14-Day Recursive Daily Forecast (Jan 1-14, 2018)")
    axes[1].set_ylabel("Daily Consumption (GWh)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylim(980, 1710)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(loc="lower left", fontsize=8.5)
    saved.append(_save_fig(fig, vis_dir / "10_future_24m_and_14d_forecast.png"))

    return saved
