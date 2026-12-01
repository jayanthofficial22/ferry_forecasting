# Executive Summary — Short-Term Ferry Ticket Demand Forecasting
*Toronto Island Park ferry operations · data 2015-05 to 2025-12 · back-test on 2025*

## Bottom line
Machine-learning forecasts cut short-term error by roughly **30–40 %** versus the simple "assume the last interval repeats" approach, and they hold up out to two hours. They are reliable enough to support staffing and crowd-management decisions, with explicit uncertainty ranges.

## Key findings
- **Demand is intensely seasonal.** July and August carry about 50 % of annual ticket sales. Weekends (Sat+Sun) carry about 41 % of sales, against 29 % if days were equal. On a typical summer day, sales and redemptions peak between 11:00 and 14:00.
- **Best models:** Gradient Boosting, XGBoost and Random Forest perform almost identically. For 1-hour-ahead sales, average error is about **17.5 tickets per 15 minutes**, versus 24.9 for the naive baseline and 31.3 for "same time last week".
- **Accuracy declines gracefully with lead time.** Error rises only about 20 % between 15-minute and 2-hour forecasts for the best models, against 55–80 % for baselines.
- **Spike detection:** at the 1-hour horizon, the best models miss about **5 %** of high-demand intervals (≥229 tickets per 15 minutes, the top 5 % historically), against about 10 % for the naive baseline.
- **Uncertainty is quantified.** The 90 % prediction bands contain the actual value about **89 %** of the time for the ML models, with a typical 1-hour band width of about 63 tickets.
- **Statistical time-series models were not competitive** here. Prophet and the SARIMAX variant ignore recent conditions or react poorly to sudden surges, and had errors close to or above "same time last week".

## Recommendations
1. Use the gradient-boosting forecast with its 90 % band as the operational planning signal for the next 15 minutes to 2 hours; staff to the upper band during peak summer windows.
2. Treat a forecast whose upper band exceeds about 230 tickets per 15 minutes as a crowd-management alert.
3. Expect forecasts to be least reliable on unusually hot, event-driven or weather-disrupted days, because no weather or event data is used yet. Adding weather, holiday and event feeds is the highest-value next improvement.
4. Retrain at least annually, and monitor error and band coverage monthly.

## Limits to keep in mind
Typical error is still large relative to the average 15-minute volume (about 38 % MAPE on intervals with at least 10 tickets), driven by surges. Forecasts are back-tested, not yet validated live.
