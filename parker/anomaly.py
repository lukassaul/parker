"""Context-conditioned anomaly scoring on the feature table.

    python3 -m parker.anomaly tables/E08 --describe          # sanity summary, paste-able
    python3 -m parker.anomaly tables/E08                     # score, print top 25, write CSV
    python3 -m parker.anomaly tables/E04 tables/E08 tables/E22 --top 40 --quicklook 10

Method
------
For each feature y_k, fit quantile models q16, q50, q84 of y_k given context c
(gradient boosting, NaN-tolerant), cross-fitted over 6 h blocks so every
residual is out-of-sample:

    z_k = (y_k - q50(c)) / ((q84(c) - q16(c)) / 2)

Scores per window:
    z_max    : max_k |z_k|                         (single-feature outliers)
    mahal    : robust Mahalanobis distance of z    (unusual combinations)
    iforest  : isolation-forest score on z         (same, nonparametric)
    corr_*   : Fisher-z departure of a rolling pair correlation from its global value
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .build import load_table

CONTEXT = ["r_AU", "VR", "log_n_r2", "log_T_p", "theta_BR", "polarity", "log_B_r2", "log_beta_p", "M_A"]

FEATURES_LOG = ["dB_over_B", "compressibility", "f_break_over_fci", "f_sigma_peak_over_fci",
                "ion_band_power_frac", "strahl_contrast_300eV", "strahl_contrast_600eV",
                "halo_perp_500eV", "kurt_1s", "kurt_10s"]
FEATURES_LIN = ["B_coherence", "frac_BR_reversed", "alpha_inertial", "alpha_kinetic",
                "sigma_peak_b", "dop_at_peak", "theta_kB_at_peak", "wave_occupancy",
                "strahl_S_300eV", "strahl_hw_300eV", "strahl_hw_600eV", "strahl_hw_dlnE",
                "counterstream_300eV", "halo_slope", "sunward_deficit_300eV"]

CORR_PAIRS = [("wave_occupancy", "strahl_hw_300eV"), ("sigma_peak_b", "strahl_S_300eV"),
              ("dB_over_B", "halo_perp_500eV"), ("f_break_over_fci", "strahl_hw_300eV"),
              ("wave_occupancy", "halo_slope"), ("dB_over_B", "strahl_hw_300eV")]


def _safe_log(x):
    x = np.asarray(x, float)
    return np.where(x > 0, np.log10(np.where(x > 0, x, 1)), np.nan)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    n = d["n_e"].where(np.isfinite(d.get("n_e", np.nan)), d["n_p"]) if "n_e" in d else d["n_p"]
    d["log_n_r2"] = _safe_log(n * d["r_AU"] ** 2)
    d["log_T_p"] = _safe_log(d["T_p"])
    d["log_B_r2"] = _safe_log(d["B_r2"])
    d["log_beta_p"] = _safe_log(d["beta_p"])
    X = d[[c for c in CONTEXT if c in d]].astype(float)
    Y = {}
    for c in FEATURES_LOG:
        if c in d:
            Y["log_" + c] = _safe_log(d[c])
    for c in FEATURES_LIN:
        if c in d:
            Y[c] = d[c].astype(float)
    Y = pd.DataFrame(Y, index=d.index)
    Y = Y.loc[:, Y.notna().mean() > 0.2]          # drop features that are mostly missing
    return X, Y


def residuals(X, Y, t0, block="6h", n_folds=5, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    groups = (pd.to_datetime(t0).dt.floor(block)).astype("int64")
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % n_folds))
    fold = groups.map(fold_of).to_numpy()
    Z = pd.DataFrame(np.nan, index=Y.index, columns=Y.columns)
    for col in Y.columns:
        y = Y[col].to_numpy()
        ok = np.isfinite(y)
        for k in range(n_folds):
            tr, te = ok & (fold != k), ok & (fold == k)
            if tr.sum() < 200 or te.sum() == 0:
                continue
            q = {}
            for a in (0.16, 0.5, 0.84):
                m = HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=120,
                                                  learning_rate=0.05, min_samples_leaf=40)
                m.fit(X.to_numpy()[tr], y[tr])
                q[a] = m.predict(X.to_numpy()[te])
            scale = np.maximum((q[0.84] - q[0.16]) / 2, 1e-6)
            Z.loc[Y.index[te], col] = (y[te] - q[0.5]) / scale
    return Z


def multivariate_scores(Z: pd.DataFrame, seed=0):
    from sklearn.covariance import MinCovDet
    from sklearn.ensemble import IsolationForest

    Zf = Z.clip(-20, 20)
    ok = Zf.notna().mean(1) > 0.7
    Zi = Zf[ok].fillna(0.0).to_numpy()
    out = pd.DataFrame(index=Z.index, columns=["mahal", "iforest"], dtype=float)
    if len(Zi) > 5 * Z.shape[1]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mcd = MinCovDet(random_state=seed, support_fraction=0.75).fit(Zi)
        out.loc[ok, "mahal"] = np.sqrt(mcd.mahalanobis(Zi))
        iso = IsolationForest(n_estimators=300, random_state=seed).fit(Zi)
        out.loc[ok, "iforest"] = -iso.score_samples(Zi)
    return out


def corr_breaks(df: pd.DataFrame, window=24):
    """Fisher-z departure of rolling correlation (window rows) from global."""
    out = {}
    for a, b in CORR_PAIRS:
        if a not in df or b not in df:
            continue
        x, y = df[a].astype(float), df[b].astype(float)
        g = x.corr(y, method="spearman")
        r = x.rolling(window, min_periods=window // 2, center=True).corr(y)
        n = (x.notna() & y.notna()).rolling(window, center=True, min_periods=1).sum()
        out[f"corr_{a}__{b}"] = (np.arctanh(r.clip(-0.999, 0.999)) - np.arctanh(np.clip(g, -0.999, 0.999))) \
            * np.sqrt(np.maximum(n - 3, 1))
    return pd.DataFrame(out, index=df.index)


def score(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, Y = prepare(df)
    Z = residuals(X, Y, df["t0"])
    S = multivariate_scores(Z)
    S["z_max"] = Z.abs().max(1)
    S["z_argmax"] = Z.abs().idxmax(1, skipna=True) if Z.notna().any().any() else None
    S = S.join(corr_breaks(df))
    corr_cols = [c for c in S if c.startswith("corr_")]
    S["corr_max"] = S[corr_cols].abs().max(1) if corr_cols else np.nan
    # combined rank: mean percentile of the three main scores
    S["rank_score"] = S[["z_max", "mahal", "iforest", "corr_max"]].rank(pct=True).mean(1)
    return S, Z


def top_drivers(zrow: pd.Series, n=4) -> str:
    z = zrow.dropna()
    z = z.reindex(z.abs().sort_values(ascending=False).index)[:n]
    return ", ".join(f"{k}={v:+.1f}" for k, v in z.items())


def describe(df: pd.DataFrame):
    pd.set_option("display.width", 200)
    print(f"rows {len(df)}  span {df.t0.min()} -> {df.t0.max()}")
    print("mag_product:", df.get("mag_product", pd.Series()).value_counts(dropna=False).to_dict())
    num = df.select_dtypes("number")
    d = pd.DataFrame({"valid": num.notna().mean().round(2),
                      "p05": num.quantile(0.05), "p50": num.median(), "p95": num.quantile(0.95)})
    with pd.option_context("display.max_rows", 200, "display.float_format", "{:.3g}".format):
        print(d.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+", help="table stems, e.g. tables/E08")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default="tables/anomalies.csv")
    ap.add_argument("--quicklook", type=int, default=0, help="make quick-look plots for the top N")
    a = ap.parse_args(argv)
    df = pd.concat([load_table(t)[0].assign(table=Path(t).name) for t in a.tables], ignore_index=True)
    df = df.sort_values("t0").reset_index(drop=True)
    if a.describe:
        return describe(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S, Z = score(df)
    res = df[["t0", "table", "r_AU"]].join(S)
    res["drivers"] = [top_drivers(Z.loc[i]) for i in res.index]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.join(Z.add_prefix("z_")).to_csv(a.out, index=False)
    # collapse overlapping windows into events (keep best per 30 min)
    top = res.sort_values("rank_score", ascending=False)
    picked, taken = [], []
    for i, row in top.iterrows():
        if all(abs((row.t0 - t).total_seconds()) > 1800 for t in taken):
            picked.append(i); taken.append(row.t0)
        if len(picked) >= a.top:
            break
    cols = ["t0", "table", "r_AU", "rank_score", "z_max", "mahal", "corr_max", "drivers"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.float_format", "{:.2f}".format):
        print(res.loc[picked, cols].to_string(index=False))
    print(f"\nfull scores + z residuals: {a.out}")
    if a.quicklook:
        from .quicklook import quicklook
        for i in picked[: a.quicklook]:
            t = res.loc[i, "t0"]
            quicklook(t - pd.Timedelta("50min"), t + pd.Timedelta("60min"),
                      out=f"figures/anomaly_{t:%Y%m%dT%H%M}.png")


if __name__ == "__main__":
    main()
