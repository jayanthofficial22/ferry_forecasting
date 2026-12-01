# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support
Toronto Island Park ferry ticket data, 2015-05-01 to 2025-12-21 (15-minute intervals)

## 1. Objective
Forecast ticket **sales** and **redemptions** for the next 15 min, 30 min, 1 h and 2 h, compare baseline, machine-learning and time-series methods, and quantify forecast uncertainty.

## 2. Data and preparation
- 261,538 rows (`Timestamp` = interval end, `Sales Count`, `Redemption Count`); timestamps unique and sorted chronologically.
- On a complete 15-minute grid there are 373,189 intervals, so 111,651 (30 %) are absent. No row in the source has both counts equal to zero, so the source evidently omits empty intervals. **Absent intervals were filled with 0 (no activity), not interpolated.** Most absences fall between 00:00 and 06:00; this assumption should be confirmed with the data owner.
- Evaluation is restricted to target intervals from 06:00 to 23:59, when service operates.

## 3. Exploratory findings
| Pattern | Observation |
|---|---|
| Seasonality | July + August ≈ 50 % of all sales; Dec–Mar each < 2 %. |
| Day of week | Saturday and Sunday ≈ 41 % of sales (vs 28.6 % if uniform); Fridays and Mondays next. |
| Time of day | Mean sales per 15 min rise from ~9 at 07:00 to ~90 at 11:00–14:00, then decline to ~13 by 22:00. Redemptions peak slightly later (~97 at 12:00). |
| Volume | 2016–2019 about 1.2–1.5 M sales/year (2017 dipped to 0.68 M); 2020 collapsed to 0.37 M (COVID) and recovered to ~1.5 M by 2023–2025. |
| Distribution | Heavy tail: median 13 tickets per interval, 95th percentile (active hours) 229, maximum 7,229. |

Figures can be regenerated from `outputs/eda_*.csv`.

## 4. Method
**Features (40, all known at forecast origin t):** lags t, t-1, t-2, t-4, t-8, same time yesterday (t-96) and last week (t-672); rolling mean (1 h, 2 h, 4 h, 24 h), std and max (1–4 h); hour, minute of day, day of week, month, day of year, weekend flag; lags of the *other* series (sales ↔ redemptions).

**Targets:** value of the interval at t+h for h = 1, 2, 4, 8 steps (direct multi-horizon forecasting).

**Validation:** expanding-window rolling origin. For each test year 2023, 2024 and 2025 the models were trained only on earlier years and evaluated on the entire test year with no shuffling. Headline results use 2025.

**Models**
- Baselines: Naive (last value), Moving average (last hour), Seasonal naive (same time last week), Linear regression on lag features.
- ML: Random Forest (multi-output, 40 trees), Gradient Boosting (scikit-learn histogram-based), XGBoost.
- Time series: SARIMAX (AR(3) errors with daily, weekly and annual Fourier terms on log1p counts; a full daily-seasonal SARIMA is impractical at 15-minute resolution) and Prophet (yearly/weekly/daily seasonality plus Canadian holidays, fitted on 3 years at 30-minute sampling). Prophet and SARIMAX's seasonal part do not use recent observations as strongly as the ML models, so Prophet's accuracy does not vary with horizon.

**Uncertainty:** 90 % prediction intervals from empirical residual quantiles by hour of day, computed from the *previous* year's out-of-sample errors (a split-conformal style approach), applied to every model.

**Metrics:** MAE, RMSE, MAPE (only intervals with ≥10 actual tickets, as MAPE is undefined near zero), forecast accuracy % = 100 × (1 − ΣAbsError/ΣActual).

## 5. Results (2025 test year, sales; redemptions are similar)
MAE in tickets per 15-minute interval (average volume ≈ 50):

| Model | 15 min | 30 min | 1 h | 2 h |
|---|---|---|---|---|
| **Gradient boosting** | **16.6** | **17.0** | **17.5** | 19.9 |
| XGBoost | 16.6 | 17.2 | 17.7 | **19.8** |
| Random forest | 16.6 | 17.3 | 17.7 | 20.2 |
| Linear regression | 17.5 | 18.5 | 20.6 | 27.0 |
| Naive | 21.2 | 22.4 | 24.9 | 32.9 |
| Moving average | 19.2 | 21.0 | 25.0 | 34.3 |
| Seasonal naive (1 wk) | 31.3 | 31.3 | 31.3 | 31.3 |
| Prophet | 36.0 | 36.0 | 36.0 | 36.0 |
| SARIMAX (Fourier+AR) | 30.8 | 34.7 | 42.5 | 48.3 |

- **Tree-based ML models are clearly best and nearly indistinguishable from each other.** The 1-hour error is 30 % below naive and 44 % below same-time-last-week.
- **Rolling validation is stable.** 1-hour MAE for gradient boosting was 18.7 (2023), 17.7 (2024) and 17.5 (2025); the three tree-based models led in all three years.
- **MAPE** (≥10 tickets) for gradient boosting: 37 % at 15 min rising to 45 % at 2 h; naive: 52 % → 76 %.
- Redemptions: gradient boosting MAE 17.2 (15 min) → 19.9 (2 h), against naive 23.2 → 35.8.
- Prophet's weak accuracy (and under-coverage, below) shows that **intraday state matters**: knowing the last hour's demand is worth more than a well-fitted calendar. Using Prophet's trend and holiday output as an additional feature for the ML models is a promising extension.
- The SARIMAX variant underperforms: fitting log counts with a pure AR structure responds poorly to sudden surges and the back-transform biases forecasts downward. It is retained for completeness, not as a recommendation.

### Uncertainty and KPIs (sales, 1-hour horizon, 2025)
| Model | Forecast accuracy % | Error drift (MAE 2h ÷ 15m) | Peak miss rate % | 90 % band width | Actual coverage % |
|---|---|---|---|---|---|
| XGBoost | 69.8 | 1.19 | 4.9 | 63 | 89.1 |
| Gradient boosting | 70.2 | 1.20 | 5.0 | 63 | 89.3 |
| Random forest | 69.9 | 1.21 | 5.4 | 64 | 89.3 |
| Linear regression | 64.9 | 1.55 | 6.8 | 71 | 89.1 |
| Naive | 57.5 | 1.55 | 9.8 | 82 | 89.5 |
| Prophet | 38.5 | 1.00 | 14.4 | 136 | **76.8** |
| SARIMAX | 27.4 | 1.57 | 92.8 | 146 | 87.9 |

- Calibration is good for every model except Prophet: nominal 90 % bands cover 88–91 %. Better models achieve **narrower** bands at the same coverage (63 vs 82 tickets for naive), which is the practical benefit of accuracy.
- **Peak definition:** a peak is an interval with ≥229 tickets (95th percentile of 2015–2024 active-hour sales); the forecast "flags" it if it reaches ≥129 (the 90th percentile). 1,785 such peaks occurred in 2025.
- **Forecast lead time:** the best models flagged peaks on average 114 minutes ahead (maximum possible 120), against ~104 for naive. This KPI is weakly discriminating, because spikes last several intervals and even a naive forecast flags the later ones from earlier readings; peak miss rate is the more informative measure.

## 6. Recommendations
1. Deploy gradient boosting (or XGBoost) as the planning forecast, showing the 90 % band; staff to the upper band at peak times (11:00–14:00, weekends, July–August).
2. Alert when the upper band exceeds ~230 tickets per 15 minutes.
3. Add exogenous drivers: weather (temperature, precipitation), holidays, special events, and ferry capacity/schedule. Surges not explained by the calendar are the main residual error.
4. Retrain annually and monitor monthly MAE and band coverage; recalibrate the intervals when coverage drifts below ~85 %.
5. Consider forecasting cumulative demand over the next hour and queue-length proxies, which are more directly actionable than a single future interval.

## 7. Limitations
- The 0-fill assumption for absent intervals (Section 2).
- Metrics are for a single test year per fold; 2025 data ends 21 December.
- Random forest used 40 trees on subsampled data and gradient boosting is the histogram variant, for compute reasons; hyper-parameters were not tuned extensively.
- Prophet and SARIMAX are simplified for 15-minute data (Section 4).
- Intervals are marginal (by hour of day) and not conditional on current volatility.
- Forecasts are back-tested only; no live validation.

## 8. Reproducibility
`pipeline.py` regenerates all results in about 13 minutes on one CPU; `app.py` is the Streamlit dashboard (Forecast, Model comparison, Uncertainty and KPI tabs).
