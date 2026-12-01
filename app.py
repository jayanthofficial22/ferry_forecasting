"""Toronto Island Ferry - Short-Term Demand Forecasting dashboard.
Run:  streamlit run app.py      (needs ./outputs from pipeline.py)
"""
import pandas as pd, numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Ferry Demand Forecasting", layout="wide")
OUT = "outputs"

@st.cache_data
def load():
    p = pd.read_parquet(f"{OUT}/predictions_2025.parquet")
    for c in ("target", "horizon", "model"): p[c] = p[c].astype(str)
    return (p, pd.read_csv(f"{OUT}/metrics_2025.csv"), pd.read_csv(f"{OUT}/kpis.csv"),
            pd.read_csv(f"{OUT}/intervals.csv"), pd.read_csv(f"{OUT}/folds.csv"))
P, M, K, I, F = load()
HOR = ["15 min", "30 min", "1 hour", "2 hours"]; STEPS = {"15 min": 1, "30 min": 2, "1 hour": 4, "2 hours": 8}
models = sorted(P.model.unique())

st.title("⛴️ Toronto Island Ferry – Short-Term Ticket Demand Forecasting")
st.caption("Back-tested on 2025 data; models trained only on earlier years. Intervals are 90% empirical prediction intervals.")

with st.sidebar:
    st.header("Controls")
    target = st.radio("Quantity", ["Sales", "Redemptions"])
    model = st.selectbox("Model", models, index=models.index("XGBoost") if "XGBoost" in models else 0)
    compare = st.multiselect("Compare with", [m for m in models if m != model],
                             default=[m for m in ["Seasonal naive (1 wk)"] if m in models])
    horizon = st.select_slider("Forecast horizon", HOR, value="1 hour")
    tmin, tmax = P.target_ts.min().date(), P.target_ts.max().date()
    d = st.date_input("Date", value=pd.Timestamp("2025-07-12").date(), min_value=tmin, max_value=tmax)
    t = st.time_input("Forecast issued at (origin time)", value=pd.Timestamp("2025-07-12 12:00").time(), step=900)
    show_ci = st.checkbox("Show 90% confidence band", True)

origin = pd.Timestamp.combine(d, t)
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Model comparison", "Uncertainty", "KPIs"])

with tab1:
    sel = P[(P.target == target) & (P.horizon == horizon)]
    day = sel[(sel.target_ts >= origin.normalize()) & (sel.target_ts < origin.normalize() + pd.Timedelta(days=1))]
    mday = day[day.model == model].sort_values("target_ts")
    fig = go.Figure()
    if mday.empty:
        st.warning("No data for that date.")
    else:
        if show_ci:
            fig.add_trace(go.Scatter(x=mday.target_ts, y=mday.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=mday.target_ts, y=mday.lo, fill="tonexty", line=dict(width=0),
                                     fillcolor="rgba(31,119,180,.2)", name="90% band"))
        fig.add_trace(go.Scatter(x=mday.target_ts, y=mday.actual, name="Actual", line=dict(color="black")))
        fig.add_trace(go.Scatter(x=mday.target_ts, y=mday.pred, name=model, line=dict(color="#1f77b4")))
        for c in compare:
            cd = day[day.model == c].sort_values("target_ts")
            fig.add_trace(go.Scatter(x=cd.target_ts, y=cd.pred, name=c, line=dict(dash="dot")))
        fig.add_vline(x=origin + pd.Timedelta(minutes=15 * STEPS[horizon]), line_dash="dash", line_color="red")
        fig.update_layout(title=f"{target} per 15 min – forecasts made {horizon} ahead (red line = chosen origin + horizon)",
                          xaxis_title="Interval time", yaxis_title="Tickets", height=430, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    st.subheader(f"Next 2 hours from {origin:%Y-%m-%d %H:%M}")
    rows = []
    for h in HOR:
        r = P[(P.target == target) & (P.horizon == h) & (P.model == model) &
              (P.origin_ts == origin)]
        if len(r):
            r = r.iloc[0]
            rows.append({"Horizon": h, "Interval ending": r.target_ts, "Forecast": round(r.pred),
                         "90% low": round(r.lo), "90% high": round(r.hi), "Actual": round(r.actual),
                         "Inside band": "✅" if r.lo <= r.actual <= r.hi else "❌"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        fc = pd.DataFrame(rows); x = fc["Interval ending"]
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=x, y=fc["90% high"], line=dict(width=0), showlegend=False))
        f2.add_trace(go.Scatter(x=x, y=fc["90% low"], fill="tonexty", line=dict(width=0),
                                fillcolor="rgba(31,119,180,.2)", name="90% band"))
        f2.add_trace(go.Scatter(x=x, y=fc["Forecast"], mode="lines+markers", name="Forecast"))
        f2.add_trace(go.Scatter(x=x, y=fc["Actual"], mode="lines+markers", name="Actual", line=dict(color="black")))
        f2.update_layout(height=320, yaxis_title="Tickets per 15 min")
        st.plotly_chart(f2, width="stretch")
    else:
        st.info("No forecast issued at that exact 15-minute origin – pick a time on the quarter hour within the data range.")

with tab2:
    st.subheader("2025 test-set accuracy (06:00–23:59 target intervals)")
    m = M[(M.target == target)]
    piv = m.pivot(index="model", columns="horizon", values="MAE")[HOR].round(2)
    st.markdown("**MAE (tickets per 15 min)** – lower is better")
    st.dataframe(piv.style.highlight_min(axis=0, color="#c8e6c9"), width="stretch")
    st.markdown("**RMSE**"); st.dataframe(m.pivot(index="model", columns="horizon", values="RMSE")[HOR].round(2), width="stretch")
    st.markdown("**MAPE % (intervals with ≥10 actual tickets)**"); st.dataframe(m.pivot(index="model", columns="horizon", values="MAPE")[HOR].round(1), width="stretch")
    ch = go.Figure()
    for mo in piv.index: ch.add_trace(go.Scatter(x=HOR, y=piv.loc[mo], mode="lines+markers", name=mo))
    ch.update_layout(title="Horizon-wise MAE", yaxis_title="MAE", height=380); st.plotly_chart(ch, width="stretch")
    st.markdown("**Rolling-origin validation (MAE at chosen horizon, by test year)**")
    st.dataframe(F[(F.target == target) & (F.horizon == horizon)].pivot(index="model", columns="fold", values="MAE").round(2), width="stretch")

with tab3:
    i = I[(I.target == target) & (I.fold == 2025)]
    st.markdown("**Interval coverage (target 90%) and mean band width, 2025**")
    cv = i.pivot(index="model", columns="horizon", values="coverage")[HOR].round(1)
    bw = i.pivot(index="model", columns="horizon", values="band_width")[HOR].round(1)
    c1, c2 = st.columns(2)
    c1.markdown("Coverage %"); c1.dataframe(cv, width="stretch")
    c2.markdown("Band width (tickets)"); c2.dataframe(bw, width="stretch")
    st.caption("Bands are widths of empirical residual quantiles by hour of day, calibrated on the previous year's out-of-sample errors.")

with tab4:
    k = K[K.target == target].set_index("model")
    k = k.rename(columns={"forecast_accuracy_1h": "Forecast accuracy % (1h)", "error_drift_2h_vs_15m": "Error drift (MAE 2h ÷ 15m)",
                          "peak_miss_rate_pct": "Peak miss rate % (1h)", "band_width_1h": "Band width (1h)",
                          "coverage_1h_pct": "Coverage % (1h)", "mean_lead_time_min": "Mean peak lead time (min)"})
    st.dataframe(k[["Forecast accuracy % (1h)", "Error drift (MAE 2h ÷ 15m)", "Peak miss rate % (1h)",
                    "Band width (1h)", "Coverage % (1h)", "Mean peak lead time (min)"]].round(2), width="stretch")
    st.caption(f"Peak = actual ≥ 95th percentile of 2015–2024 active-hour demand ({K[K.target==target].peak_p95.iloc[0]:.0f} tickets/15 min); "
               f"a forecast 'flags' it if ≥ the 90th percentile ({K[K.target==target].peak_p90.iloc[0]:.0f}). "
               "Lead time = longest horizon (15–120 min) at which the spike was still flagged; undetected spikes count as 0.")
