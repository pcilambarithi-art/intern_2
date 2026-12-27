# Energy Demand Predictive Modeling & Time-Series Forecasting

An end-to-end **Predictive Modeling, Trend Analysis, and Data-Driven Forecasting** project built on **12 years (`2006–2017`) of Open Power System Data (OPSD) for Germany** (`4,383` daily observations of national electricity consumption, wind power, and solar generation).

The project demonstrates systematic historical data cleaning, seasonal-trend decomposition, ADF stationarity testing, zero-leakage lag/Fourier feature engineering, side-by-side **Regression vs. Time-Series model benchmarking**, multi-step forward forecasting with 95% prediction intervals, an executed Jupyter Notebook, automated tests, and an interactive **Streamlit** dashboard.

---

## Key Results Summary

### Daily Predictive Regression (`2016–2017` Chronological Holdout, `n = 731` Days)

| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting Regressor** | **22.98** | **41.10** | **1.74%** | **0.9356** |
| Random Forest Regressor | 23.69 | 44.72 | 1.80% | 0.9238 |
| Ridge Regression (`alpha=10.0`) | 30.10 | 52.03 | 2.29% | 0.8968 |
| Seasonal Naive Baseline (`Lag-7`) | 50.97 | 93.09 | 3.79% | 0.6698 |

### Monthly Open-Loop Time-Series Forecasting (`2016–2017` Holdout, `24` Months)

| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: |
| Seasonal Naive (`Lag-12`) | 20.96 | 27.73 | 1.50% | 0.8673 |
| **SARIMA`(0,1,1)(0,1,1,12)`** | **23.74** | **29.54** | **1.69%** | **0.8495** |
| Holt-Winters Exponential Smoothing | 28.43 | 34.80 | 2.03% | 0.7911 |
| Trend + Fourier Ridge Regression | 47.84 | 53.22 | 3.42% | 0.5114 |

### Key Analytical Findings

- **Data Cleaning Audit:** Verified all `4,383` daily timestamps (`2006-01-01` to `2017-12-31`), preserved pre-launch structural nulls (Wind pre-`2010`, Solar pre-`2012`), interpolated post-launch sensor/DST dropouts (`2` Wind days, `4` Solar days), recomputed `Wind+Solar` for `2012+`, and flagged `2` genuine holiday IQR troughs (`2009-04-12` Easter & `2009-05-31` Pentecost) without breaking daily continuity.
- **Weekly & Seasonal Structure:** Weekday demand averages **`1,413.49 GWh/day`** vs. **`1,151.79 GWh/day`** on weekends; monthly demand peaks in **February (`1,452.46 GWh/day`)** and troughs in **August (`1,249.99 GWh/day`)**.
- **Renewable Growth:** Combined `Wind+Solar` generation expanded from **`201.50 GWh/day` (`16.19%` share)** in `2012` to **`379.59 GWh/day` (`27.88%` share)** in `2017`.
- **Stationarity (ADF Test):** Raw monthly series `p = 0.0856` → first-differenced (`d = 1`) `p = 0.0235`, justifying SARIMA seasonal/first differencing.

### Visual Highlights

| Daily Holdout Comparison | 24-Month & 14-Day Forward Forecast |
| :---: | :---: |
| ![Daily Actual vs Predicted](visualizations/07_daily_actual_vs_predicted_holdout.png) | ![Forward Forecasts](visualizations/10_future_24m_and_14d_forecast.png) |

---

## Project Structure

```text
intern_2/
├── dataset/
│   ├── opsd_germany_daily.csv             # Raw OPSD Germany dataset (2006–2017, 4,383 rows)
│   ├── cleaned_energy_daily.csv           # Cleaned & outlier-audited daily dataset
│   ├── monthly_energy_summary.csv         # Monthly aggregated consumption & renewables (144 rows)
│   ├── daily_test_predictions.csv         # 2016–2017 holdout predictions & residuals
│   └── future_forecasts.csv               # 24-month SARIMA/HW + 14-day recursive HGBR forecasts
├── notebooks/
│   └── predictive_modeling_forecasting.ipynb  # Complete executed Jupyter notebook
├── src/
│   ├── __init__.py
│   ├── forecasting_pipeline.py            # Cleaning, lag/Fourier features, regression & time-series models
│   └── visualizations.py                  # Generates 10 EDA, decomposition, evaluation & forecast charts
├── models/
│   ├── daily_hgbr_model.joblib            # Trained HistGradientBoosting Regressor
│   ├── daily_rf_model.joblib              # Trained Random Forest Regressor
│   ├── daily_ridge_model.joblib           # Trained Ridge Regression Pipeline
│   ├── daily_feature_list.joblib          # Exact ordered 19-feature schema
│   ├── monthly_sarima_model.joblib        # Compact SARIMA(0,1,1)(0,1,1,12) parameters & series
│   ├── monthly_hw_model.joblib            # Fitted Holt-Winters Exponential Smoothing model
│   └── model_metadata.json                # Cleaning audit, ADF test & evaluation benchmarks
├── visualizations/                        # 10 high-resolution PNG charts
├── project_report/
│   └── Predictive_Modeling_Forecasting_Report.md
├── tests/
│   └── test_pipeline.py                   # Pipeline, consistency & Streamlit AppTest suite
├── app.py                                 # Interactive Streamlit Forecasting Studio
├── train.py                               # Reproducible end-to-end training & chart script
├── requirements.txt
└── README.md
```

---

## Setup & How to Run Locally (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Re-run training, evaluation, model export, and chart generation (optional — artifacts are already included):**
   ```powershell
   python train.py
   ```

3. **Run automated verification tests (pipeline + forecast consistency + Streamlit AppTest):**
   ```powershell
   python tests\test_pipeline.py
   ```

4. **Launch the interactive Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.
