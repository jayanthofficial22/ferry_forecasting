"""
Short-term ferry ticket demand forecasting pipeline.
Run:  python pipeline.py  [path/to/Toronto_Island_Ferry_Tickets.csv]
Outputs (./outputs): predictions_2025.parquet, metrics_*.csv, kpis.csv, eda_*.csv, folds.csv
"""
import sys, time, warnings, os
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import xgboost as xgb

CSV = sys.argv[1] if len(sys.argv) > 1 else "Toronto_Island_Ferry_Tickets.csv"
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
HORIZONS = {"15 min": 1, "30 min": 2, "1 hour": 4, "2 hours": 8}   # steps of 15 min
TARGETS = {"Sales": "Sales Count", "Redemptions": "Redemption Count"}
FOLDS = [2023, 2024, 2025]          # rolling-origin (expanding window) test years
ACTIVE = (6, 23)                    # evaluation / training hours (06:00-23:59)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

# ---------------------------------------------------------------- 1. prepare
raw = pd.read_csv(CSV, parse_dates=["Timestamp"]).sort_values("Timestamp")
assert raw.Timestamp.is_unique
grid = pd.date_range(raw.Timestamp.min(), raw.Timestamp.max(), freq="15min")
df = raw.set_index("Timestamp")[list(TARGETS.values())].reindex(grid)
# The source never stores an all-zero interval (0 rows with both counts == 0),
# so an absent 15-min row means "no activity" -> fill with 0 (not interpolation).
n_missing = int(df.isna().all(axis=1).sum()); df = df.fillna(0).astype("float32")
df.columns = list(TARGETS.keys()); df.index.name = "ts"
log(f"grid {len(df):,} intervals, {n_missing:,} absent rows filled with 0")

# ---------------------------------------------------------------- 2. features
def make_features(df):
    F = pd.DataFrame(index=df.index)
    for c in df.columns:
        s = df[c]
        for l in (1, 2, 4, 8, 96, 672):                 # t-1,2,4,8, same time yesterday / last week
            F[f"{c}_lag{l}"] = s.shift(l - 0)           # value known at origin t = lag counted from t
        for w in (4, 8, 16, 96):
            r = s.rolling(w)
            F[f"{c}_rmean{w}"] = r.mean()
            if w <= 16:
                F[f"{c}_rstd{w}"] = r.std(); F[f"{c}_rmax{w}"] = r.max()
        F[f"{c}_lag0"] = s                               # value at the origin interval itself
    ix = F.index
    F["hour"] = ix.hour; F["minute_of_day"] = ix.hour * 60 + ix.minute
    F["dow"] = ix.dayofweek; F["month"] = ix.month; F["weekend"] = (ix.dayofweek >= 5).astype(int)
    F["doy"] = ix.dayofyear
    return F.astype("float32")
X_all = make_features(df)
# lag definitions: 'lagK' = value K intervals before the ORIGIN interval t (lag0 = t, lag1 = t-1 ...)
# (shift(l) gives t-l; lag0 added separately). Origin t is the last observed interval.
log(f"features: {X_all.shape[1]}")

def targets_for(col, h):                      # value at t+h, indexed by origin t
    return df[col].shift(-h)

# ---------------------------------------------------------------- 3. EDA tables
eda = df.copy(); eda["hour"] = eda.index.hour; eda["dow"] = eda.index.dayofweek
eda["month"] = eda.index.month; eda["year"] = eda.index.year
eda.groupby("hour")[["Sales", "Redemptions"]].mean().to_csv(f"{OUT}/eda_hour.csv")
eda.groupby("dow")[["Sales", "Redemptions"]].sum().to_csv(f"{OUT}/eda_dow.csv")
eda.groupby("month")[["Sales", "Redemptions"]].sum().to_csv(f"{OUT}/eda_month.csv")
eda.groupby("year")[["Sales", "Redemptions"]].sum().to_csv(f"{OUT}/eda_year.csv")
hw = eda[eda.index.month.isin([6, 7, 8])].pivot_table(index="hour", columns="dow", values="Sales", aggfunc="mean")
hw.to_csv(f"{OUT}/eda_heat_summer.csv")

# ---------------------------------------------------------------- 4. models
def active_mask(ix): return (ix.hour >= ACTIVE[0]) & (ix.hour <= ACTIVE[1])

def run_fold(year):
    """Train on all data before `year`; predict every origin in `year`. Returns dict[(target,h)] -> DataFrame(model columns)."""
    tr_ix = df.index[(df.index.year < year)]
    te_ix = df.index[(df.index.year == year)]
    tr_ix = tr_ix[active_mask(tr_ix)]
    tr_ix = tr_ix[(tr_ix >= X_all.index[700])]            # drop warm-up rows of lags
    out = {}
    # multi-output random forest, one per target (all horizons at once)
    for tname, tcol in TARGETS.items():
        Xtr, Xte = X_all.loc[tr_ix], X_all.loc[te_ix]
        Y = pd.concat({k: targets_for(tname, h) for k, h in HORIZONS.items()}, axis=1)
        Ytr = Y.loc[tr_ix]; ok = Ytr.notna().all(axis=1)
        rf = RandomForestRegressor(n_estimators=40, max_depth=14, min_samples_leaf=30,
                                   max_features=0.5, max_samples=0.25, n_jobs=-1, random_state=0)
        rf.fit(Xtr[ok.values].fillna(0), Ytr[ok])
        rf_pred = pd.DataFrame(rf.predict(Xte.fillna(0)), index=te_ix, columns=Y.columns)
        for hname, h in HORIZONS.items():
            ytr = Ytr[hname]; m = ytr.notna().values
            P = pd.DataFrame(index=te_ix)
            s = df[tname]
            # baselines (all known at origin t)
            P["Naive"] = s.loc[te_ix].values
            P["Moving average"] = s.rolling(4).mean().loc[te_ix].values
            P["Seasonal naive (1 wk)"] = s.shift(672 - h).loc[te_ix].values
            lr = LinearRegression().fit(Xtr[m].fillna(0), ytr[m])
            P["Linear regression"] = lr.predict(Xte.fillna(0))
            P["Random forest"] = rf_pred[hname].values
            hgb = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                min_samples_leaf=40, random_state=0)
            hgb.fit(Xtr[m], ytr[m]); P["Gradient boosting"] = hgb.predict(Xte)
            xg = xgb.XGBRegressor(n_estimators=250, max_depth=6, learning_rate=0.06, subsample=0.7,
                                  colsample_bytree=0.7, min_child_weight=20, tree_method="hist", n_jobs=1)
            xg.fit(Xtr[m], ytr[m]); P["XGBoost"] = xg.predict(Xte)
            out[(tname, hname)] = P
        log(f"fold {year} {tname} done")
    return out

def fourier(ix, K_d=8, K_w=3, K_y=3):
    t = np.arange(len(ix)); cols = {}
    mod = ix.hour.values * 4 + ix.minute.values // 15
    wk = ix.dayofweek.values * 96 + mod; doy = ix.dayofyear.values
    for k in range(1, K_d + 1):
        cols[f"d_s{k}"] = np.sin(2*np.pi*k*mod/96); cols[f"d_c{k}"] = np.cos(2*np.pi*k*mod/96)
    for k in range(1, K_w + 1):
        cols[f"w_s{k}"] = np.sin(2*np.pi*k*wk/672); cols[f"w_c{k}"] = np.cos(2*np.pi*k*wk/672)
    for k in range(1, K_y + 1):
        cols[f"y_s{k}"] = np.sin(2*np.pi*k*doy/365.25); cols[f"y_c{k}"] = np.cos(2*np.pi*k*doy/365.25)
    return pd.DataFrame(cols, index=ix)

def sarimax_forecasts(year, tname):
    """SARIMAX = AR(3) errors + Fourier seasonality (daily/weekly/annual), fitted on the 2 years before `year`.
    Multi-step forecasts from every origin via the exact AR recursion on the regression residual."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    tr = df.loc[f"{year-2}-01-01":f"{year-1}-12-31", tname]
    # log1p stabilises variance; forecast mean is back-transformed (slight downward bias, noted in report)
    ytr = np.log1p(tr); Xtr = fourier(tr.index)
    res = SARIMAX(ytr.values, exog=Xtr.values, order=(3, 0, 0), trend="c").fit(disp=False, maxiter=60)
    p = res.params; const = p[0]; k = Xtr.shape[1]
    beta = p[1:1+k]; phi = p[1+k:1+k+3]
    te = df.loc[f"{year}-01-01":f"{year}-12-31", tname].index
    last = df.loc[:f"{year}-12-31"].index[-1]
    full_ix = pd.date_range(f"{year-1}-12-25", last + pd.Timedelta(hours=3), freq="15min")
    Xf = fourier(full_ix); mu = const + Xf.values @ beta
    z = np.log1p(df[tname].reindex(full_ix).values) - mu            # AR residual process (NaN beyond data end)
    pos = pd.Series(np.arange(len(full_ix)), index=full_ix)
    o = pos.loc[te].values
    res_out = {}
    hmax = max(HORIZONS.values())
    zz = np.zeros((len(o), hmax + 3)); zz[:, 0:3] = np.stack([z[o-2], z[o-1], z[o]], 1)
    for j in range(3, hmax + 3):
        zz[:, j] = phi[0]*zz[:, j-1] + phi[1]*zz[:, j-2] + phi[2]*zz[:, j-3]
    for hname, h in HORIZONS.items():
        yh = np.expm1(mu[o + h] + zz[:, 2 + h]); res_out[hname] = np.clip(yh, 0, None)
    return pd.DataFrame(res_out, index=te)

def prophet_frame(year):
    from prophet import Prophet
    import logging; logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)
    outs = {}
    for tname in TARGETS:
        tr = df.loc[f"{year-3}-01-01":f"{year-1}-12-31", tname]
        tr = tr[active_mask(tr.index)].reset_index(); tr.columns = ["ds", "y"]
        tr = tr.iloc[::2]                                          # every 30 min to fit on 1 CPU
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True,
                    changepoint_prior_scale=0.05, uncertainty_samples=0)
        m.add_country_holidays("CA")
        m.fit(tr)
        te = df.loc[f"{year}-01-01":f"{year}-12-31"].index
        fc = m.predict(pd.DataFrame({"ds": te}))
        outs[tname] = pd.Series(np.clip(fc["yhat"].values, 0, None), index=te)
    return outs

# ---------------------------------------------------------------- 5. run folds
results, sarimax_res, prophet_res = {}, {}, {}
for yr in FOLDS:
    results[yr] = run_fold(yr)
    log(f"fold {yr} ML complete")
    for tname in TARGETS:
        sarimax_res[(yr, tname)] = sarimax_forecasts(yr, tname)
    log(f"fold {yr} SARIMAX complete")
for yr in FOLDS:
    try: prophet_res[yr] = prophet_frame(yr)
    except Exception as e: log(f"prophet failed {yr}: {e}"); prophet_res[yr] = None
    log(f"fold {yr} Prophet complete")

# attach TS models, actuals
for yr in FOLDS:
    for (tname, hname), P in results[yr].items():
        h = HORIZONS[hname]
        P["SARIMAX (Fourier+AR)"] = sarimax_res[(yr, tname)][hname].reindex(P.index).values
        if prophet_res[yr] is not None:
            # Prophet is state-less: its forecast for the target time t+h
            P["Prophet"] = prophet_res[yr][tname].shift(-h).reindex(P.index).values
        P.insert(0, "actual", df[tname].shift(-h).reindex(P.index).values)
        P.dropna(subset=["actual"], inplace=True)

MODELS = [c for c in results[FOLDS[-1]][("Sales", "15 min")].columns if c != "actual"]
log(f"models: {MODELS}")

# ---------------------------------------------------------------- 6. metrics
def metrics(a, p):
    e = p - a; mask = a >= 10
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()),
                MAPE=(np.abs(e[mask]) / a[mask]).mean() * 100,
                Accuracy=100 * (1 - np.abs(e).sum() / max(a.sum(), 1e-9)))
rows = []
for yr in FOLDS:
    for (tname, hname), P in results[yr].items():
        P2 = P[active_mask(P.index + pd.Timedelta(minutes=15*HORIZONS[hname]))]  # active TARGET hours
        for m in MODELS:
            if m not in P2: continue
            rows.append(dict(fold=yr, target=tname, horizon=hname, model=m, **metrics(P2.actual.values, P2[m].values)))
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/folds.csv", index=False)
M[M.fold == 2025].drop(columns="fold").to_csv(f"{OUT}/metrics_2025.csv", index=False)

# ---------------------------------------------------------------- 7. prediction intervals (split-conformal by hour)
ALPHA = 0.10   # 90% interval
def interval_halfwidths(cal, model):
    """Empirical residual quantiles, by hour of day, from the previous fold's out-of-sample year."""
    r = (cal.actual - cal[model]); h = cal.index.hour
    q = pd.DataFrame({"r": r.values, "h": h}).groupby("h")["r"]
    lo = q.quantile(ALPHA/2); hi = q.quantile(1-ALPHA/2)
    return lo, hi

all_rows = []
cov_rows = []
for yr in FOLDS[1:]:
    cal_yr = yr - 1
    for (tname, hname), P in results[yr].items():
        cal = results[cal_yr][(tname, hname)]
        for m in MODELS:
            lo, hi = interval_halfwidths(cal, m)
            hrs = P.index.hour.values + 0   # hour of the TARGET time
            hrs_origin = P.index.hour
            l = P[m].values + lo.reindex(hrs_origin).fillna(0).values
            u = P[m].values + hi.reindex(hrs_origin).fillna(0).values
            l = np.clip(l, 0, None); u = np.clip(u, 0, None)
            act = active_mask(P.index + pd.Timedelta(minutes=15*HORIZONS[hname]))
            cov_rows.append(dict(fold=yr, target=tname, horizon=hname, model=m,
                                 coverage=float(((P.actual >= l) & (P.actual <= u))[act].mean() * 100),
                                 band_width=float((u - l)[act].mean())))
            if yr == FOLDS[-1]:
                all_rows.append(pd.DataFrame({
                    "origin_ts": P.index, "target_ts": P.index + pd.Timedelta(minutes=15*HORIZONS[hname]), "target": tname, "horizon": hname, "model": m,
                    "actual": P.actual.values, "pred": P[m].values, "lo": l, "hi": u}))
C = pd.DataFrame(cov_rows); C.to_csv(f"{OUT}/intervals.csv", index=False)
pred = pd.concat(all_rows, ignore_index=True)
for c in ("actual", "pred", "lo", "hi"): pred[c] = pred[c].astype("float32")
for c in ("target", "horizon", "model"): pred[c] = pred[c].astype("category")
pred.to_parquet(f"{OUT}/predictions_2025.parquet", index=False)
log(f"predictions saved {len(pred):,} rows")

# ---------------------------------------------------------------- 8. KPIs
train_nonzero = df.loc[:"2024-12-31"]
kp = []
for tname in TARGETS:
    act = train_nonzero[tname][active_mask(train_nonzero.index)]
    p95, p90 = act.quantile(0.95), act.quantile(0.90)
    for m in MODELS:
        flags = {}; mae = {}
        for hname, h in HORIZONS.items():
            P = results[2025][(tname, hname)]
            tgt_ix = P.index + pd.Timedelta(minutes=15*h)
            ok = active_mask(tgt_ix)
            a = P.actual[ok]; p = P[m][ok]
            mae[hname] = float(np.abs(a - p).mean())
            flags[hname] = pd.Series((p >= p90).values, index=tgt_ix[ok])    # forecast made h steps earlier flagged the spike
            peaks = a.values >= p95
            flags[hname + "_peak"] = pd.Series(peaks, index=tgt_ix[ok])
        # peak miss rate @ 1 hour horizon; lead time = longest horizon that still flagged the peak
        peak_idx = flags["1 hour_peak"][flags["1 hour_peak"]].index
        miss = 1 - flags["1 hour"].reindex(peak_idx).fillna(False).mean()
        leads = []
        for ts in peak_idx:
            lead = 0
            for hname, h in HORIZONS.items():
                if bool(flags[hname].get(ts, False)): lead = max(lead, 15*h)
            leads.append(lead)
        sub = C[(C.fold == 2025) & (C.target == tname) & (C.model == m)]
        kp.append(dict(target=tname, model=m,
                       forecast_accuracy_1h=float(M[(M.fold == 2025) & (M.target == tname) & (M.model == m) & (M.horizon == "1 hour")].Accuracy.iloc[0]),
                       error_drift_2h_vs_15m=mae["2 hours"] / max(mae["15 min"], 1e-9),
                       peak_miss_rate_pct=100 * miss, n_peaks=len(peak_idx),
                       band_width_1h=float(sub[sub.horizon == "1 hour"].band_width.iloc[0]),
                       coverage_1h_pct=float(sub[sub.horizon == "1 hour"].coverage.iloc[0]),
                       mean_lead_time_min=float(np.mean(leads)) if leads else np.nan,
                       peak_p95=float(p95), peak_p90=float(p90)))
pd.DataFrame(kp).to_csv(f"{OUT}/kpis.csv", index=False)
log("done")
