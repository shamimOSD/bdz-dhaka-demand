
import numpy as np, pandas as pd
HORIZON, INITIAL_TRAIN, WARMUP, SEASONAL_M = 28, 300, 14, 7
SEASON_OF = {12:"Winter",1:"Winter",2:"Winter",3:"Pre-monsoon",4:"Pre-monsoon",
             5:"Pre-monsoon",6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",
             10:"Post-monsoon",11:"Post-monsoon"}

def make_folds(n, initial_train=INITIAL_TRAIN, horizon=HORIZON, warmup=WARMUP):
    folds, start, k = [], warmup, 0
    while True:
        tr_end = start + initial_train + k*horizon
        te_end = tr_end + horizon
        if te_end > n: break
        folds.append((np.arange(start, tr_end), np.arange(tr_end, te_end))); k += 1
    return folds

def _mase_denom(y, m=SEASONAL_M):
    y = np.asarray(y, float)
    d = np.abs(y[m:] - y[:-m]); d = d[np.isfinite(d)]
    return d.mean() if len(d) else np.nan

def compute_metrics(y_true, y_pred, y_train):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) == 0: return {k: np.nan for k in ["MASE","MAE","RMSE","MAPE","R2","n"]}
    e = y_true - y_pred; den = _mase_denom(y_train)
    ss_res = (e**2).sum(); ss_tot = ((y_true - y_true.mean())**2).sum()
    return {"MASE": float(np.abs(e).mean()/den) if den and np.isfinite(den) else np.nan,
            "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
            "MAPE": float(100*np.abs(e/y_true).mean()),
            "R2": float(1-ss_res/ss_tot) if ss_tot > 0 else np.nan, "n": int(len(y_true))}

class ColumnPredictor:
    def __init__(self, col): self.col = col
    def fit(self, X, y): return self
    def predict(self, X): return np.asarray(X[self.col], float)

def run_backtest(frames, model_fn, name, feature_cols, seeds=(42,),
                 log_target=False, impute=False, verbose=True):
    preds, rows = [], []
    for zone, df in frames.items():
        folds = make_folds(len(df)); n_fail = 0
        for seed in seeds:
            for fi, (tr, te) in enumerate(folds):
                trd, ted = df.iloc[tr], df.iloc[te]
                ok = trd["demand"].notna()
                Xtr, Xte = trd.loc[ok, feature_cols].copy(), ted[feature_cols].copy()
                ytr = trd.loc[ok, "demand"].astype(float)
                if impute:
                    med = Xtr.median(numeric_only=True)
                    Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
                tgt = np.log(ytr) if log_target else ytr
                try:
                    m = model_fn(seed).fit(Xtr, tgt)
                    p = np.asarray(m.predict(Xte), float)
                    if log_target: p = np.exp(p)
                except Exception as ex:
                    n_fail += 1; p = np.full(len(Xte), np.nan)
                    if n_fail == 1: print(f"    [{name}/{zone}] fail: {type(ex).__name__}: {ex}")
                preds.append(pd.DataFrame({"date": ted.index, "zone": zone, "model": name,
                                           "seed": seed, "fold": fi,
                                           "y_true": ted["demand"].values, "y_pred": p}))
                r = compute_metrics(ted["demand"].values, p, ytr.values)
                r.update({"zone": zone, "model": name, "seed": seed, "fold": fi}); rows.append(r)
        if verbose:
            print(f"  {name:<20} {zone:<8} {len(folds)} folds x {len(seeds)} seed"
                  + (f"  [{n_fail} FAIL]" if n_fail else ""))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(rows)

def summarise(M):
    g = M.groupby(["model","zone"])[["MASE","MAE","RMSE","MAPE","R2"]].agg(["mean","std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.round(4).reset_index()

def by_season(P):
    P = P.copy(); P["season"] = pd.to_datetime(P["date"]).dt.month.map(SEASON_OF)
    rows = []
    for (m_, z, s), g in P.groupby(["model","zone","season"]):
        e = g["y_true"] - g["y_pred"]
        rows.append({"model": m_, "zone": z, "season": s, "n": len(g),
                     "MAE": float(e.abs().mean()),
                     "MAPE": float(100*(e/g["y_true"]).abs().mean())})
    return pd.DataFrame(rows)

def pooled_metrics(P):
    rows = []
    for (m_, z), g in P.groupby(["model","zone"]):
        ok = g["y_true"].notna() & g["y_pred"].notna()
        yt, yp = g.loc[ok,"y_true"], g.loc[ok,"y_pred"]
        if len(yt) == 0:
            rows.append({"model": m_, "zone": z, "n": 0, "R2_pooled": np.nan,
                         "MAE_pooled": np.nan, "MAPE_pooled": np.nan}); continue
        ss_res = ((yt-yp)**2).sum(); ss_tot = ((yt-yt.mean())**2).sum()
        rows.append({"model": m_, "zone": z, "n": int(ok.sum()),
                     "R2_pooled": float(1-ss_res/ss_tot),
                     "MAE_pooled": float((yt-yp).abs().mean()),
                     "MAPE_pooled": float(100*((yt-yp)/yt).abs().mean())})
    return pd.DataFrame(rows)

def relative_mase(S, reference="naive_seasonal7"):
    ref = S[S.model == reference].set_index("zone")["MASE_mean"]
    S = S.copy(); S["rMASE"] = [r.MASE_mean/ref[r.zone] for r in S.itertuples()]
    return S

def report(M, P, reference="naive_seasonal7"):
    S = relative_mase(summarise(M), reference)
    S = S.merge(pooled_metrics(P), on=["model","zone"], how="left")
    return S[["model","zone","MASE_mean","MASE_std","rMASE",
              "MAE_pooled","MAPE_pooled","R2_pooled"]].sort_values(
              ["zone","MASE_mean"]).round(4)

def block_bootstrap_dates(dates, block_len=14, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.asarray(sorted(pd.unique(dates))); n = len(d)
    nb = int(np.ceil(n/block_len))
    for _ in range(n_boot):
        st = rng.integers(0, max(1, n-block_len), size=nb)
        idx = np.concatenate([np.arange(s, min(s+block_len, n)) for s in st])[:n]
        yield d[idx]
