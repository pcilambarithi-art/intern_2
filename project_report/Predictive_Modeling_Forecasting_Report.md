# Project Report: Predictive Modeling, Trend Analysis & Data-Driven Forecasting

**Project Domain:** Supervised Regression & Time-Series Forecasting  
**Dataset:** Open Power System Data (OPSD) — Germany Daily Electricity Consumption & Renewables (`opsd_germany_daily.csv`, 2006–2017)  
**Models:** HistGradientBoosting Regressor, Random Forest Regressor, Ridge Regression, Seasonal Naive Baselines, SARIMA `(0,1,1)(0,1,1,12)`, Holt-Winters Exponential Smoothing  
**Tech Stack:** Python 3.14, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, Joblib, Streamlit, Jupyter Notebook

---

## 1. Executive Summary

Accurate electricity demand forecasting enables grid operators and energy planners to balance baseload generation, integrate variable renewable sources, and prevent costly reserve shortfalls. In this project, we built a reproducible end-to-end predictive modeling and time-series forecasting system on **12 years (`4,383` days) of German national grid telemetry (`2006-01-01` to `2017-12-31`)**.

Following systematic data auditing, continuity verification, post-launch telemetry interpolation, and strictly causal feature engineering (`19` lag, rolling, calendar, and cyclical Fourier features with zero same-day leakage), models were evaluated on a strict **2-year chronological holdout (`2016–2017`, `731` days / `24` months)**.

- **Daily Predictive Regression Winner:** **`HistGradientBoosting Regressor`** achieved **`R² = 0.9356`**, **`MAE = 22.98 GWh`**, **`RMSE = 41.10 GWh`**, and **`MAPE = 1.74%`**, reducing error by **54.9%** relative to the `Seasonal Naive (Lag-7)` baseline (`MAE = 50.97 GWh`, `R² = 0.6698`).
- **Monthly Time-Series Winner:** **`SARIMA(0,1,1)(0,1,1,12)`** achieved **`R² = 0.8495`**, **`MAE = 23.74 GWh`**, and **`MAPE = 1.69%`** across an open-loop **24-month** horizon, outperforming both Holt-Winters Exponential Smoothing (`R² = 0.7911`, `MAE = 28.43 GWh`) and deterministic Trend + Fourier Ridge (`R² = 0.5114`).
- **Interactive Deployment:** A verified **Streamlit** forecasting studio (`app.py`) provides single-day custom scenario prediction, recursive multi-day forecasting, interactive SARIMA/Holt-Winters 24-month projections with 95% confidence intervals, and full cleaning audit transparency.

---

## 2. Problem Statement & Objectives

1. **Clean & Preprocess Historical Telemetry:** Validate timestamp continuity, distinguish structural pre-launch missingness from sensor dropouts, and flag statistical holiday outliers without breaking calendar continuity.
2. **Analyze Long-Term Trends & Seasonality:** Decompose 144 monthly observations (`2006–2017`) into trend, seasonal, and residual components, quantify weekday vs. weekend regimes, and measure wind/solar renewable expansion.
3. **Verify Stationarity & Autocorrelation:** Apply the Augmented Dickey-Fuller (`ADF`) test and inspect `ACF`/`PACF` plots to justify seasonal ARIMA differencing and weekly/annual lag structures.
4. **Benchmark Regression & Time-Series Models:** Compare baseline, linear, tree-ensemble, exponential smoothing, and SARIMA architectures on strict out-of-time holdout periods (`2016–2017`).
5. **Evaluate & Visualize Predictions:** Report `MAE`, `RMSE`, `MAPE`, `sMAPE`, and `R²`; inspect residual distributions and feature importances; and generate forward forecasts for `2018–2019`.

---

## 3. Data Understanding & Cleaning Audit

The raw OPSD file (`dataset/opsd_germany_daily.csv`) contains **`4,383` rows and `5` columns** (`Date`, `Consumption`, `Wind`, `Solar`, `Wind+Solar`). Auditing (`src/forecasting_pipeline.py`) uncovered specific structural and sensor issues handled transparently:

| Cleaning / Audit Step | Rule / Finding | Records Affected | Outcome |
| :--- | :--- | :---: | :--- |
| Calendar Continuity Check | `pd.date_range('2006-01-01', '2017-12-31', freq='D')` | 0 missing days | `4,383` contiguous days |
| Duplicate & Invalid Date Check | Strict format `%Y-%m-%d` & unique index check | 0 invalid / 0 dups | `4,383` unique days |
| Pre-Launch Structural Nulls | Wind started `2010-01-01`; Solar started `2012-01-01` | `1,461` Wind / `2,191` Solar | Preserved `NaN` pre-launch |
| Post-Launch Wind Outages | Missing readings on `2011-12-14` & `2014-03-12` | 2 days | Time-interpolated |
| Post-Launch Solar Outages | DST weekend gaps (`2013-03-30/31`, `2014-03-29/30`) | 4 days | Time-interpolated |
| `Wind+Solar` Consistency | Recompute `Wind + Solar` across all `2012+` records | 5 missing/gap days fixed | Exact arithmetic match |
| Negative Readings Check | Verify `val >= 0` across all telemetry columns | 0 rows | All physical readings valid |
| IQR Outlier Detection | `Consumption < 858.01` or `> 1817.61` GWh | 2 days (`2009-04-12`, `2009-05-31`) | Flagged (Easter/Pentecost), retained |

> **Why IQR outliers were flagged rather than deleted:** `2009-04-12` (`842.40 GWh`) and `2009-05-31` (`853.30 GWh`) correspond to **Easter Sunday** and **Pentecost Sunday**, respectively — authentic industrial holiday shutdowns. Deleting time-series rows would corrupt lag offsets (`Lag_1`, `Lag_7`) and break daily index alignment.

---

## 4. Trend Analysis & Exploratory Findings

- **Overall Demand Distribution (`2006–2017`):** Daily electricity consumption spans **`842.40` to `1,709.57 GWh`**, with mean **`1,338.68 GWh`** (`std = 165.78 GWh`) and median **`1,367.12 GWh`**.
- **Bimodal Weekly Cycle:** Weekday consumption averages **`1,413.49 GWh/day`** versus **`1,151.79 GWh/day`** on weekends — a **`261.70 GWh/day` (`22.7%`)** industrial weekday uplift.
- **Annual Weather Seasonality:** Monthly average load peaks in **February (`1,452.46 GWh/day`)** and **January (`1,433.78 GWh/day`)** due to winter heating and lighting, and reaches its trough in **August (`1,249.99 GWh/day`)**.
- **Energiewende Renewable Surge (`2012–2017`):** Combined `Wind+Solar` generation nearly doubled from **`201.50 GWh/day`** (`16.19%` of consumption) in `2012` to **`379.59 GWh/day`** (`27.88%` of consumption) in `2017`.
- **Stationarity (ADF Test on Monthly Series):**
  - Raw monthly mean series: `ADF = -2.6371`, `p = 0.085560` (non-stationary at `α = 0.05`).
  - First-differenced (`d = 1`) series: `ADF = -3.1441`, `p = 0.023458` (stationary, directly validating `d = 1` in SARIMA).

---

## 5. Feature Engineering (Zero Data Leakage)

To predict daily electricity consumption (`Consumption` at day $t$) using regression models without leakage, `engineer_daily_regression_features()` constructs **19 strictly causal predictors**:

- **Autoregressive Lags:** `Lag_1` (yesterday), `Lag_7` (same weekday last week), `Lag_14` (2 weeks ago), `Lag_364` (same weekday 52 weeks ago).
- **Rolling Regime Statistics (computed on `shift(1)`):** `Roll_Mean_7`, `Roll_Std_7`, `Roll_Mean_30`.
- **Calendar & Holiday Flags:** `Year_Index`, `Month`, `Day_Of_Week`, `Day_Of_Year`, `Is_Weekend`, `Is_Holiday_Window` (`Dec 23 – Jan 3` year-end industrial slowdown).
- **Cyclical Fourier Harmonics:** 1st & 2nd annual harmonics (`Sin_Year_1`, `Cos_Year_1`, `Sin_Year_2`, `Cos_Year_2`) plus weekly harmonics (`Sin_Week_1`, `Cos_Week_1`).

The 2006 year provides warm-up history for `Lag_364`, yielding **`3,288` training days (`2007–2015`)** and **`731` holdout test days (`2016–2017`)**.

---

## 6. Model Evaluation & Benchmarks

### 6.1 Daily Regression Holdout (`2016-01-01` to `2017-12-31`, `n = 731` Days)

| Rank | Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | sMAPE (%) | R² |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **HistGradientBoosting Regressor** | **22.98** | **41.10** | **1.74%** | **1.71%** | **0.9356** |
| **2** | Random Forest Regressor | 23.69 | 44.72 | 1.80% | 1.76% | 0.9238 |
| **3** | Ridge Regression (`alpha=10.0`) | 30.10 | 52.03 | 2.29% | 2.25% | 0.8968 |
| **4** | Seasonal Naive Baseline (`Lag-7`) | 50.97 | 93.09 | 3.79% | 3.76% | 0.6698 |

**Key Diagnostic Observations:**
- Top Random Forest feature importances confirm physical domain intuition: `Lag_7` (`29.7%`), `Lag_364` (`14.2%`), `Roll_Mean_7` (`12.6%`), `Sin_Week_1` (`11.5%`), and `Lag_1` (`11.2%`).
- Holdout residuals for `HistGradientBoosting Regressor` are tightly centered near zero (`mean = 0.92 GWh`, `std = 41.12 GWh`); larger negative spikes occur primarily on non-year-end movable public holidays (e.g., German Unity Day on Oct 3 and Good Friday).

### 6.2 Monthly Open-Loop Time-Series Holdout (`2016-01` to `2017-12`, `24` Months)

| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | sMAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Seasonal Naive (`Lag-12`)** | **20.96** | **27.73** | **1.50%** | **1.50%** | **0.8673** |
| **SARIMA`(0,1,1)(0,1,1,12)`** | **23.74** | **29.54** | **1.69%** | **1.71%** | **0.8495** |
| Holt-Winters Exponential Smoothing | 28.43 | 34.80 | 2.03% | 2.06% | 0.7911 |
| Trend + Fourier Ridge Regression | 47.84 | 53.22 | 3.42% | 3.50% | 0.5114 |

> **Why global linear Trend+Fourier Ridge underperformed on monthly holdout:** German electricity consumption drifted downward during 2008–2013 and stabilized around `~1,382–1,384 GWh/day` during 2014–2017. Extrapolating a rigid global linear slope predicted lower demand than reality, whereas seasonal-differenced `SARIMA(0,1,1)(0,1,1,12)` adapted smoothly to the post-2014 plateau and provided calibrated **95% prediction intervals**.

---

## 7. Multi-Step Forward Forecasts (`2018–2019`)

Refitting the validated models on the full 12-year record (`2006–2017`):
- **14-Day Recursive Daily Forecast (`2018-01-01` to `2018-01-14`, HistGradientBoosting):** Accurately forecasts the New Year's Day holiday dip (`1,276.73 GWh` on Mon `2018-01-01`), ramps through winter workweek peaks (`1,460.97` → `1,536.18` → `1,552.48 GWh`), and drops cleanly over the `Jan 6–7` weekend (`1,317.69` / `1,277.44 GWh`).
- **24-Month SARIMA Forecast (`2018-01` to `2019-12`):** Projects winter peaks of **`1,508.52 GWh/day`** (`Feb 2018`, 95% CI `[1,436.16, 1,580.89]`) and **`1,512.71 GWh/day`** (`Feb 2019`), and late-summer troughs near **`1,304–1,308 GWh/day`** (`Aug 2018` / `Aug 2019`).

---

## 8. Visualizations & Automated Verification

| Daily Holdout Actual vs. Predicted | 24-Month & 14-Day Forward Forecasts |
| :---: | :---: |
| ![Daily Holdout Predictions](../visualizations/07_daily_actual_vs_predicted_holdout.png) | ![Forward Forecasts](../visualizations/10_future_24m_and_14d_forecast.png) |

Automated verification (`tests/test_pipeline.py`) confirms:
- Exact 19-feature alignment across training, recursive forecasting, and live Streamlit predictions.
- Key-order invariance for single-day scenario predictions.
- 100% numeric consistency between saved prediction CSVs (`daily_test_predictions.csv`, `future_forecasts.csv`) and `model_metadata.json` / reloaded Joblib models.
- Zero exceptions under headless `streamlit.testing.v1.AppTest` rendering and button interaction.
