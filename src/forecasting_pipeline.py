"""End-to-end data cleaning, feature engineering, regression, and time-series forecasting pipeline.

Dataset: Open Power System Data (OPSD) Germany Daily Electricity Consumption & Renewables (2006-2017).
Provides reproducible preprocessing, chronological train/test evaluation, regression and classical
time-series modeling, recursive daily forecasting, and Joblib artifact management.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

# Chronological split boundary: 2007-2015 train (with 2006 warm-up lags), 2016-2017 holdout test (731 days / 24 months)
TEST_START_DATE = "2016-01-01"
WIND_START_DATE = "2010-01-01"
SOLAR_START_DATE = "2012-01-01"

DAILY_MODEL_FEATURES: list[str] = [
    "Year_Index",
    "Month",
    "Day_Of_Week",
    "Day_Of_Year",
    "Is_Weekend",
    "Is_Holiday_Window",
    "Sin_Year_1",
    "Cos_Year_1",
    "Sin_Year_2",
    "Cos_Year_2",
    "Sin_Week_1",
    "Cos_Week_1",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_364",
    "Roll_Mean_7",
    "Roll_Std_7",
    "Roll_Mean_30",
]

DAILY_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "ridge": "Ridge Regression",
    "rf": "Random Forest Regressor",
    "hgbr": "HistGradientBoosting Regressor",
}

MONTHLY_SARIMA_ORDER = (0, 1, 1)
MONTHLY_SARIMA_SEASONAL_ORDER = (0, 1, 1, 12)


def compute_regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute standardized accuracy metrics (MAE, RMSE, MAPE, sMAPE, R2) for any model."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    nonzero = yt != 0
    mape = float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0) if np.any(nonzero) else 0.0
    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(np.where(denom > 0, 200.0 * np.abs(yt - yp) / denom, 0.0)))
    r2 = float(r2_score(yt, yp))
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_Pct": round(mape, 2),
        "sMAPE_Pct": round(smape, 2),
        "R2": round(r2, 4),
    }


def load_and_clean_daily_data(raw_csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load OPSD daily CSV, validate timestamp continuity, clean telemetry gaps, and flag outliers."""
    raw_df = pd.read_csv(raw_csv_path)
    raw_rows = int(len(raw_df))

    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"]).sort_values("Date")

    exact_dups = int(df.duplicated().sum())
    date_dups = int(df["Date"].duplicated().sum())
    if exact_dups or date_dups:
        df = df.drop_duplicates(subset=["Date"], keep="first")

    df = df.set_index("Date")
    full_grid = pd.date_range(df.index.min(), df.index.max(), freq="D")
    missing_calendar_days = int(len(full_grid) - len(df))
    df = df.reindex(full_grid)
    df.index.name = "Date"

    # Audit missing values before imputation
    raw_nulls = {col: int(raw_df[col].isna().sum()) for col in ["Consumption", "Wind", "Solar", "Wind+Solar"]}
    wind_post_missing = int(df.loc[WIND_START_DATE:, "Wind"].isna().sum())
    solar_post_missing = int(df.loc[SOLAR_START_DATE:, "Solar"].isna().sum())
    wind_solar_post_missing = int(df.loc[SOLAR_START_DATE:, "Wind+Solar"].isna().sum())

    # Impute continuous Consumption if any calendar gap existed, and impute post-launch telemetry gaps
    consumption_missing = int(df["Consumption"].isna().sum())
    if consumption_missing > 0:
        df["Consumption"] = df["Consumption"].interpolate(method="time")

    # Preserve structural NaN before each sensor's official launch while repairing post-launch outages
    df.loc[WIND_START_DATE:, "Wind"] = df.loc[WIND_START_DATE:, "Wind"].interpolate(method="time")
    df.loc[SOLAR_START_DATE:, "Solar"] = df.loc[SOLAR_START_DATE:, "Solar"].interpolate(method="time")
    # Recompute Wind+Solar strictly from cleaned Wind and Solar for 2012+ mathematical consistency
    df.loc[SOLAR_START_DATE:, "Wind+Solar"] = (
        df.loc[SOLAR_START_DATE:, "Wind"] + df.loc[SOLAR_START_DATE:, "Solar"]
    )

    # Check non-physical negative readings
    neg_values = {
        col: int((df[col].dropna() < 0).sum()) for col in ["Consumption", "Wind", "Solar", "Wind+Solar"]
    }

    # Detect statistical IQR outliers on Consumption (retained as genuine holiday troughs)
    q1 = float(df["Consumption"].quantile(0.25))
    q3 = float(df["Consumption"].quantile(0.75))
    iqr = q3 - q1
    iqr_low = q1 - 1.5 * iqr
    iqr_high = q3 + 1.5 * iqr
    outlier_mask = (df["Consumption"] < iqr_low) | (df["Consumption"] > iqr_high)
    iqr_outlier_dates = [str(idx.date()) for idx in df.index[outlier_mask]]

    # Enrich cleaned dataframe with descriptive calendar & renewable share indicators
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    df["Day_Name"] = df.index.day_name()
    df["Is_Weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["Is_Holiday_Window"] = (
        ((df["Month"] == 12) & (df.index.day >= 23)) | ((df["Month"] == 1) & (df.index.day <= 3))
    ).astype(int)
    df["Is_IQR_Outlier"] = outlier_mask.astype(int)
    df["Renewable_Share_Pct"] = np.where(
        df["Wind+Solar"].notna() & (df["Consumption"] > 0),
        (df["Wind+Solar"] / df["Consumption"]) * 100.0,
        np.nan,
    )
    df["Net_Load_GWh"] = np.where(
        df["Wind+Solar"].notna(),
        df["Consumption"] - df["Wind+Solar"],
        np.nan,
    )

    audit: dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "invalid_dates_removed": invalid_dates,
        "duplicate_rows_removed": exact_dups + date_dups,
        "missing_calendar_days_reindexed": missing_calendar_days,
        "raw_null_counts": raw_nulls,
        "post_launch_wind_gaps_interpolated": wind_post_missing,
        "post_launch_solar_gaps_interpolated": solar_post_missing,
        "post_launch_wind_solar_recomputed": wind_solar_post_missing,
        "negative_values_found": neg_values,
        "consumption_iqr_bounds": [round(iqr_low, 2), round(iqr_high, 2)],
        "consumption_iqr_outliers_flagged": len(iqr_outlier_dates),
        "consumption_iqr_outlier_dates": iqr_outlier_dates,
        "weekday_mean_gwh": round(float(df.loc[df["Is_Weekend"] == 0, "Consumption"].mean()), 2),
        "weekend_mean_gwh": round(float(df.loc[df["Is_Weekend"] == 1, "Consumption"].mean()), 2),
    }
    return df, audit


def build_calendar_features_for_dates(dates: pd.DatetimeIndex, base_year: int = 2006) -> pd.DataFrame:
    """Create calendar and cyclical Fourier harmonic features for a DatetimeIndex."""
    month = dates.month.to_numpy()
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    day = dates.day.to_numpy()

    return pd.DataFrame(
        {
            "Year_Index": (dates.year - base_year).astype(float),
            "Month": month.astype(float),
            "Day_Of_Week": dow.astype(float),
            "Day_Of_Year": doy.astype(float),
            "Is_Weekend": (dow >= 5).astype(float),
            "Is_Holiday_Window": (((month == 12) & (day >= 23)) | ((month == 1) & (day <= 3))).astype(float),
            "Sin_Year_1": np.sin(2.0 * np.pi * doy / 365.25),
            "Cos_Year_1": np.cos(2.0 * np.pi * doy / 365.25),
            "Sin_Year_2": np.sin(4.0 * np.pi * doy / 365.25),
            "Cos_Year_2": np.cos(4.0 * np.pi * doy / 365.25),
            "Sin_Week_1": np.sin(2.0 * np.pi * dow / 7.0),
            "Cos_Week_1": np.cos(2.0 * np.pi * dow / 7.0),
        },
        index=dates,
    )


def engineer_daily_regression_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal lag, rolling, calendar, and Fourier features for daily forecasting."""
    cal_df = build_calendar_features_for_dates(cleaned_df.index)
    target = cleaned_df["Consumption"]

    # Every lag and rolling summary uses shift(1) or greater so no same-day target leaks into X
    lag_df = pd.DataFrame(
        {
            "Lag_1": target.shift(1),
            "Lag_7": target.shift(7),
            "Lag_14": target.shift(14),
            "Lag_364": target.shift(364),
            "Roll_Mean_7": target.shift(1).rolling(7).mean(),
            "Roll_Std_7": target.shift(1).rolling(7).std(),
            "Roll_Mean_30": target.shift(1).rolling(30).mean(),
        },
        index=cleaned_df.index,
    )

    features_df = pd.concat([cal_df, lag_df], axis=1)[DAILY_MODEL_FEATURES]
    features_df["Consumption"] = target
    return features_df.dropna().copy()


def _build_monthly_fourier_features(dates: pd.DatetimeIndex, base_year: int = 2006) -> pd.DataFrame:
    """Build deterministic trend + annual Fourier harmonic features for monthly trend regression."""
    months = dates.month.to_numpy()
    t_idx = (dates.year - base_year) * 12 + (months - 1)
    return pd.DataFrame(
        {
            "Time_Index": t_idx.astype(float),
            "Sin_1": np.sin(2.0 * np.pi * months / 12.0),
            "Cos_1": np.cos(2.0 * np.pi * months / 12.0),
            "Sin_2": np.sin(4.0 * np.pi * months / 12.0),
            "Cos_2": np.cos(4.0 * np.pi * months / 12.0),
            "Sin_3": np.sin(6.0 * np.pi * months / 12.0),
            "Cos_3": np.cos(6.0 * np.pi * months / 12.0),
        },
        index=dates,
    )


def prepare_monthly_series(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned daily data into continuous monthly averages and renewable metrics."""
    monthly = cleaned_df.resample("ME").agg(
        Consumption_Mean=("Consumption", "mean"),
        Consumption_Total=("Consumption", "sum"),
        Wind_Mean=("Wind", "mean"),
        Solar_Mean=("Solar", "mean"),
        Wind_Solar_Mean=("Wind+Solar", "mean"),
        Renewable_Share_Pct=("Renewable_Share_Pct", "mean"),
    )
    monthly.index.name = "Month_End"
    return monthly


def forecast_daily_recursive(
    history_series: pd.Series,
    model: Any,
    horizon_days: int = 14,
    feature_list: list[str] = DAILY_MODEL_FEATURES,
) -> pd.DataFrame:
    """Generate true multi-step recursive daily predictions starting one day after history_series ends."""
    history = history_series.sort_index().copy()
    last_date = history.index.max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    cal_future = build_calendar_features_for_dates(future_dates)

    # Maintain an extendable array/series buffer indexed by date for fast recursive lookup
    buf = history.copy()
    records: list[dict[str, Any]] = []

    for dt in future_dates:
        row_cal = cal_future.loc[dt].to_dict()
        past_values = buf.loc[: dt - pd.Timedelta(days=1)]
        row_lags = {
            "Lag_1": float(past_values.iloc[-1]),
            "Lag_7": float(past_values.iloc[-7]),
            "Lag_14": float(past_values.iloc[-14]),
            "Lag_364": float(past_values.iloc[-364]),
            "Roll_Mean_7": float(past_values.iloc[-7:].mean()),
            "Roll_Std_7": float(past_values.iloc[-7:].std(ddof=1)),
            "Roll_Mean_30": float(past_values.iloc[-30:].mean()),
        }
        full_row = {**row_cal, **row_lags}
        X_step = pd.DataFrame([[full_row[col] for col in feature_list]], columns=feature_list)
        pred_val = float(model.predict(X_step)[0])
        buf.loc[dt] = pred_val
        records.append(
            {
                "Date": dt,
                "Predicted_Consumption_GWh": round(pred_val, 2),
                "Day_Name": dt.day_name(),
                "Is_Weekend": int(dt.dayofweek >= 5),
            }
        )

    return pd.DataFrame(records)


def predict_single_day(
    inputs: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Predict daily consumption for a single scenario across all trained daily regression models."""
    target_date = pd.Timestamp(inputs["Date"])
    cal = build_calendar_features_for_dates(pd.DatetimeIndex([target_date])).iloc[0].to_dict()
    feature_values = {
        **cal,
        "Lag_1": float(inputs["Lag_1"]),
        "Lag_7": float(inputs["Lag_7"]),
        "Lag_14": float(inputs["Lag_14"]),
        "Lag_364": float(inputs["Lag_364"]),
        "Roll_Mean_7": float(inputs["Roll_Mean_7"]),
        "Roll_Std_7": float(inputs["Roll_Std_7"]),
        "Roll_Mean_30": float(inputs["Roll_Mean_30"]),
    }
    feature_list: list[str] = artifacts["daily_feature_list"]
    X_row = pd.DataFrame([[feature_values[col] for col in feature_list]], columns=feature_list)

    predictions: dict[str, float] = {}
    for key, display_name in DAILY_MODEL_DISPLAY_NAMES.items():
        model = artifacts[f"daily_{key}_model"]
        predictions[display_name] = round(float(model.predict(X_row)[0]), 2)

    best_model_name = artifacts["metadata"]["best_daily_model"]
    best_pred = predictions[best_model_name]
    historical_dist = np.asarray(artifacts["metadata"]["consumption_quantiles_sample"], dtype=float)
    percentile = float((historical_dist < best_pred).mean() * 100.0) if len(historical_dist) else 50.0

    return {
        "date": str(target_date.date()),
        "day_name": target_date.day_name(),
        "best_model_name": best_model_name,
        "best_prediction_gwh": best_pred,
        "all_model_predictions": predictions,
        "historical_percentile": round(percentile, 1),
        "ordered_features": X_row.iloc[0].to_dict(),
    }


def train_and_export_artifacts(
    raw_csv_path: str | Path,
    project_root: str | Path,
    test_start_date: str = TEST_START_DATE,
) -> dict[str, Any]:
    """Run full cleaning, daily regression, monthly time-series modeling, and artifact export."""
    root = Path(project_root)
    dataset_dir = root / "dataset"
    models_dir = root / "models"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean raw daily dataset
    cleaned_df, audit = load_and_clean_daily_data(raw_csv_path)
    cleaned_out = cleaned_df.reset_index()
    cleaned_out.to_csv(dataset_dir / "cleaned_energy_daily.csv", index=False)

    # 2. Engineer daily regression features & chronological split
    daily_feat_df = engineer_daily_regression_features(cleaned_df)
    train_d = daily_feat_df.loc[daily_feat_df.index < test_start_date]
    test_d = daily_feat_df.loc[daily_feat_df.index >= test_start_date]

    X_train_d, y_train_d = train_d[DAILY_MODEL_FEATURES], train_d["Consumption"]
    X_test_d, y_test_d = test_d[DAILY_MODEL_FEATURES], test_d["Consumption"]

    # Seasonal Naive baseline on daily holdout (y_hat(t) = y(t - 7))
    daily_metrics_rows: list[dict[str, Any]] = []
    baseline_metrics = compute_regression_metrics(y_test_d, test_d["Lag_7"])
    daily_metrics_rows.append({"Model": "Seasonal Naive (Lag-7)", **baseline_metrics})

    daily_models = {
        "ridge": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]),
        "rf": RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        ),
        "hgbr": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        ),
    }

    daily_test_preds: dict[str, np.ndarray] = {"Seasonal Naive (Lag-7)": test_d["Lag_7"].to_numpy()}
    for key, model in daily_models.items():
        model.fit(X_train_d, y_train_d)
        preds = model.predict(X_test_d)
        display_name = DAILY_MODEL_DISPLAY_NAMES[key]
        daily_test_preds[display_name] = preds
        m = compute_regression_metrics(y_test_d, preds)
        daily_metrics_rows.append({"Model": display_name, **m})

    daily_metrics_df = pd.DataFrame(daily_metrics_rows).sort_values("MAE").reset_index(drop=True)
    best_daily_model_name = str(daily_metrics_df.iloc[0]["Model"])
    best_daily_key = next(k for k, v in DAILY_MODEL_DISPLAY_NAMES.items() if v == best_daily_model_name)

    # Save daily holdout prediction table
    pred_df = pd.DataFrame(
        {
            "Date": test_d.index,
            "Actual_Consumption": y_test_d.to_numpy(),
            "Pred_Baseline_Lag7": np.round(daily_test_preds["Seasonal Naive (Lag-7)"], 2),
            "Pred_Ridge": np.round(daily_test_preds["Ridge Regression"], 2),
            "Pred_RandomForest": np.round(daily_test_preds["Random Forest Regressor"], 2),
            "Pred_HistGradientBoosting": np.round(daily_test_preds["HistGradientBoosting Regressor"], 2),
        }
    )
    pred_df["Residual_Best"] = np.round(
        pred_df["Actual_Consumption"] - pred_df["Pred_HistGradientBoosting"], 2
    )
    pred_df.to_csv(dataset_dir / "daily_test_predictions.csv", index=False)

    # Refit fresh cloned daily models on full feature history for forward forecasting & live inference
    X_full_d, y_full_d = daily_feat_df[DAILY_MODEL_FEATURES], daily_feat_df["Consumption"]
    full_daily_models: dict[str, Any] = {}
    for key, model in daily_models.items():
        cloned = clone(model)
        cloned.fit(X_full_d, y_full_d)
        full_daily_models[key] = cloned

    # Feature importance from Random Forest (interpretable) + permutation-style or coef magnitude from Ridge
    rf_importances = pd.DataFrame(
        {
            "Feature": DAILY_MODEL_FEATURES,
            "RF_Importance": full_daily_models["rf"].feature_importances_,
        }
    ).sort_values("RF_Importance", ascending=False)

    # 3. Monthly Time-Series Aggregation, ADF Stationarity, Decomposition & Forecasting
    monthly_df = prepare_monthly_series(cleaned_df)
    monthly_df.reset_index().to_csv(dataset_dir / "monthly_energy_summary.csv", index=False)

    monthly_series = monthly_df["Consumption_Mean"].asfreq("ME")
    adf_raw = adfuller(monthly_series)
    adf_diff1 = adfuller(monthly_series.diff().dropna())
    decomposition = seasonal_decompose(monthly_series, model="additive", period=12)

    train_m = monthly_series.loc[monthly_series.index < test_start_date]
    test_m = monthly_series.loc[monthly_series.index >= test_start_date]
    horizon_m = len(test_m)

    monthly_metrics_rows: list[dict[str, Any]] = []
    monthly_holdout_preds: dict[str, np.ndarray] = {}

    # 3a. Seasonal Naive (same month prior year, rolling 12m reference)
    naive_m = monthly_series.shift(12).loc[test_m.index].to_numpy()
    monthly_holdout_preds["Seasonal Naive (Lag-12)"] = naive_m
    monthly_metrics_rows.append({"Model": "Seasonal Naive (Lag-12)", **compute_regression_metrics(test_m, naive_m)})

    # 3b. Trend + Fourier Ridge Regression
    m_fourier_all = _build_monthly_fourier_features(monthly_series.index)
    m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    m_ridge.fit(m_fourier_all.loc[train_m.index], train_m)
    m_ridge_pred = m_ridge.predict(m_fourier_all.loc[test_m.index])
    monthly_holdout_preds["Trend + Fourier Ridge"] = m_ridge_pred
    monthly_metrics_rows.append(
        {"Model": "Trend + Fourier Ridge", **compute_regression_metrics(test_m, m_ridge_pred)}
    )

    # 3c. Holt-Winters Exponential Smoothing (additive seasonal, period=12)
    hw_holdout_fit = ExponentialSmoothing(
        train_m, trend=None, seasonal="add", seasonal_periods=12
    ).fit()
    hw_holdout_pred = hw_holdout_fit.forecast(horizon_m).to_numpy()
    monthly_holdout_preds["Holt-Winters Exponential Smoothing"] = hw_holdout_pred
    monthly_metrics_rows.append(
        {
            "Model": "Holt-Winters Exponential Smoothing",
            **compute_regression_metrics(test_m, hw_holdout_pred),
        }
    )

    # 3d. SARIMA(0,1,1)(0,1,1,12)
    sarima_holdout_fit = SARIMAX(
        train_m,
        order=MONTHLY_SARIMA_ORDER,
        seasonal_order=MONTHLY_SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarima_holdout_fc = sarima_holdout_fit.get_forecast(steps=horizon_m)
    sarima_holdout_pred = sarima_holdout_fc.predicted_mean.to_numpy()
    sarima_holdout_ci = sarima_holdout_fc.conf_int(alpha=0.05)
    monthly_holdout_preds["SARIMA(0,1,1)(0,1,1,12)"] = sarima_holdout_pred
    monthly_metrics_rows.append(
        {
            "Model": "SARIMA(0,1,1)(0,1,1,12)",
            **compute_regression_metrics(test_m, sarima_holdout_pred),
        }
    )

    monthly_metrics_df = pd.DataFrame(monthly_metrics_rows).sort_values("MAE").reset_index(drop=True)

    # Fit final full-history monthly models (all 144 months) for 24-month future forecasting (2018-2019)
    hw_full_fit = ExponentialSmoothing(
        monthly_series, trend=None, seasonal="add", seasonal_periods=12
    ).fit()
    sarima_full_fit = SARIMAX(
        monthly_series,
        order=MONTHLY_SARIMA_ORDER,
        seasonal_order=MONTHLY_SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    future_m_fc = sarima_full_fit.get_forecast(steps=24)
    future_m_mean = future_m_fc.predicted_mean
    future_m_ci = future_m_fc.conf_int(alpha=0.05)
    future_hw_mean = hw_full_fit.forecast(24)

    future_monthly_df = pd.DataFrame(
        {
            "Forecast_Type": "Monthly",
            "Date": future_m_mean.index,
            "SARIMA_Forecast_GWh": np.round(future_m_mean.to_numpy(), 2),
            "SARIMA_Lower_95": np.round(future_m_ci.iloc[:, 0].to_numpy(), 2),
            "SARIMA_Upper_95": np.round(future_m_ci.iloc[:, 1].to_numpy(), 2),
            "HoltWinters_Forecast_GWh": np.round(future_hw_mean.to_numpy(), 2),
        }
    )

    # 14-day recursive daily forecast (2018-01-01 to 2018-01-14)
    daily_14d_df = forecast_daily_recursive(
        history_series=cleaned_df["Consumption"],
        model=full_daily_models[best_daily_key],
        horizon_days=14,
    )
    daily_14d_out = daily_14d_df.copy()
    daily_14d_out.insert(0, "Forecast_Type", "Daily_14d")

    combined_future = pd.concat(
        [
            future_monthly_df,
            daily_14d_out.rename(columns={"Predicted_Consumption_GWh": "Daily_HGBR_Forecast_GWh"}),
        ],
        ignore_index=True,
    )
    combined_future.to_csv(dataset_dir / "future_forecasts.csv", index=False)

    # 4. Save Joblib artifacts & JSON metadata (store compact SARIMA spec for lossless fast reload)
    joblib.dump(DAILY_MODEL_FEATURES, models_dir / "daily_feature_list.joblib")
    for key, mod in full_daily_models.items():
        joblib.dump(mod, models_dir / f"daily_{key}_model.joblib", compress=3)
    sarima_spec = {
        "order": MONTHLY_SARIMA_ORDER,
        "seasonal_order": MONTHLY_SARIMA_SEASONAL_ORDER,
        "params": sarima_full_fit.params,
        "series": monthly_series,
        "aic": float(sarima_full_fit.aic),
    }
    joblib.dump(sarima_spec, models_dir / "monthly_sarima_model.joblib", compress=3)
    joblib.dump(hw_full_fit, models_dir / "monthly_hw_model.joblib", compress=3)

    quantiles_sample = np.round(np.quantile(cleaned_df["Consumption"].to_numpy(), np.linspace(0, 1, 101)), 2).tolist()
    metadata: dict[str, Any] = {
        "dataset_name": "Open Power System Data (OPSD) Germany Daily Electricity & Renewables",
        "cleaning_audit": audit,
        "test_start_date": test_start_date,
        "daily_train_rows": int(len(train_d)),
        "daily_test_rows": int(len(test_d)),
        "daily_features": DAILY_MODEL_FEATURES,
        "best_daily_model": best_daily_model_name,
        "daily_metrics": daily_metrics_df.to_dict(orient="records"),
        "monthly_train_rows": int(len(train_m)),
        "monthly_test_rows": int(len(test_m)),
        "adf_stationarity": {
            "raw_statistic": round(float(adf_raw[0]), 4),
            "raw_pvalue": round(float(adf_raw[1]), 6),
            "diff1_statistic": round(float(adf_diff1[0]), 4),
            "diff1_pvalue": round(float(adf_diff1[1]), 6),
        },
        "monthly_sarima_aic": round(float(sarima_full_fit.aic), 2),
        "monthly_hw_aic": round(float(hw_full_fit.aic), 2),
        "monthly_metrics": monthly_metrics_df.to_dict(orient="records"),
        "rf_top_features": rf_importances.round(4).to_dict(orient="records"),
        "consumption_quantiles_sample": quantiles_sample,
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "cleaned_df": cleaned_df,
        "audit": audit,
        "daily_feat_df": daily_feat_df,
        "daily_train_df": train_d,
        "daily_test_df": test_d,
        "daily_test_preds": daily_test_preds,
        "daily_metrics_df": daily_metrics_df,
        "daily_pred_table": pred_df,
        "rf_importances": rf_importances,
        "monthly_df": monthly_df,
        "monthly_train": train_m,
        "monthly_test": test_m,
        "monthly_holdout_preds": monthly_holdout_preds,
        "monthly_holdout_ci": sarima_holdout_ci,
        "monthly_metrics_df": monthly_metrics_df,
        "decomposition": decomposition,
        "future_monthly_df": future_monthly_df,
        "future_daily_df": daily_14d_df,
        "metadata": metadata,
    }


def load_artifacts(models_dir: str | Path) -> dict[str, Any]:
    """Load trained daily regression models, monthly time-series models, and metadata."""
    mdir = Path(models_dir)
    with open(mdir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    sarima_obj = joblib.load(mdir / "monthly_sarima_model.joblib")
    if isinstance(sarima_obj, dict) and "params" in sarima_obj:
        sarima_model = SARIMAX(
            sarima_obj["series"],
            order=sarima_obj["order"],
            seasonal_order=sarima_obj["seasonal_order"],
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).filter(sarima_obj["params"])
    else:
        sarima_model = sarima_obj

    return {
        "daily_feature_list": joblib.load(mdir / "daily_feature_list.joblib"),
        "daily_ridge_model": joblib.load(mdir / "daily_ridge_model.joblib"),
        "daily_rf_model": joblib.load(mdir / "daily_rf_model.joblib"),
        "daily_hgbr_model": joblib.load(mdir / "daily_hgbr_model.joblib"),
        "monthly_sarima_model": sarima_model,
        "monthly_hw_model": joblib.load(mdir / "monthly_hw_model.joblib"),
        "metadata": metadata,
    }
