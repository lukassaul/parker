"""Build the feature table: one row per window, mission- or encounter-wide.

    python3 -m parker.build --start 2021-04-24 --end 2021-05-04 --out tables/E08
    python3 -m parker.build --start 2021-04-24 --end 2021-05-04 --out tables/E08 --jobs 8

Writes <out>.parquet (or .pkl if pyarrow is missing) with scalar features and
<out>_spectra.npz with binned PSD / sigma_m / DOP per window on mag.FCENT.
Days are processed independently (parallel with --jobs).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import io
from .features import mag as fmag
from .features.context import context_features, window_median
from .features.electrons import pad_features

SPEC_KEYS = ("psd_trace", "sigma_m", "dop")


def _try(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"    {fn.__name__}: {e}", file=sys.stderr)
        return None


def _load_b(t0, t1, products):
    for p in products:
        b = _try(io.load_mag, t0, t1, p)
        if b is not None and len(b):
            return b, p
    return None, None


def build_day(day: dt.date, win="10min", step="5min", mag_products=("mag_full", "mag_4sa", "mag_1min")):
    win, step = pd.Timedelta(win), pd.Timedelta(step)
    d0 = pd.Timestamp(day)
    d1 = d0 + pd.Timedelta("1D")
    b, bprod = _load_b(d0, d1 + win, mag_products)
    if b is None:
        return pd.DataFrame(), {}
    b1 = _try(io.load_mag, d0 - pd.Timedelta("6h"), d1 + pd.Timedelta("6h"), "mag_1min")
    pol = (np.sign(b1["BR"].rolling("6h", center=True, min_periods=60).median())
           if b1 is not None else None)
    spi = _try(io.load_spi, d0, d1 + win)
    qtn = _try(io.load_qtn, d0, d1 + win)
    pad = _try(io.load_spe_pad, d0, d1 + win)

    tns = b.index.as_unit("ns").asi8
    barr = b[["BR", "BT", "BN"]].to_numpy()
    rows, specs = [], {k: [] for k in SPEC_KEYS}
    for t0 in pd.date_range(d0, d1, freq=step, inclusive="left"):
        t1 = t0 + win
        i0, i1 = np.searchsorted(tns, [t0.as_unit("ns").value, t1.as_unit("ns").value])
        row = {"t0": t0, "mag_product": bprod, "mag_valid_frac": 0.0}
        bu, fs, valid = fmag.resample_uniform(tns[i0:i1], barr[i0:i1]) if i1 - i0 > 64 else (None, np.nan, 0.0)
        row["mag_valid_frac"] = valid
        if bu is None:
            rows.append(row)
            for k in SPEC_KEYS:
                specs[k].append(np.full(len(fmag.FCENT), np.nan))
            continue
        mf, sp = fmag.mag_features(bu, fs)
        row.update(mf)
        for k in SPEC_KEYS:
            specs[k].append(sp[k])
        B0 = bu.mean(0)
        babs = np.linalg.norm(bu, axis=1).mean()
        if pol is not None:
            p = pol.asof(t0 + win / 2)
            rev = float(np.mean(np.sign(bu[:, 0]) != p)) if np.isfinite(p) and p != 0 else np.nan
        else:
            rev = np.nan
        row.update(context_features(window_median(spi, t0, t1), window_median(qtn, t0, t1), B0, babs, rev))
        if pad is not None:
            row.update(pad_features(pad, t0, t1, float(np.sign(B0[0]))))
        rows.append(row)
    return pd.DataFrame(rows), {k: np.array(v) for k, v in specs.items()}


def _safe_day(args):
    day, kw = args
    try:
        df, sp = build_day(day, **kw)
        print(f"  {day}: {len(df)} windows", flush=True)
        return day, df, sp
    except Exception:
        print(f"  {day}: FAILED\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return day, pd.DataFrame(), {}


def build(start, end, out, win="10min", step="5min", jobs=1):
    days = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
    kw = dict(win=win, step=step)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            res = list(ex.map(_safe_day, [(d, kw) for d in days]))
    else:
        res = [_safe_day((d, kw)) for d in days]
    res = [r for r in sorted(res, key=lambda r: r[0]) if len(r[1])]
    if not res:
        sys.exit("no windows built: check that data is downloaded for this range")
    df = pd.concat([r[1] for r in res], ignore_index=True)
    spectra = {k: np.concatenate([r[2][k] for r in res]) for k in SPEC_KEYS}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out.with_suffix(".parquet"))
        path = out.with_suffix(".parquet")
    except ImportError:
        path = out.with_suffix(".pkl")
        df.to_pickle(path)
    np.savez_compressed(out.parent / (out.name + "_spectra.npz"), f=fmag.FCENT,
                        t0=df["t0"].values.astype("datetime64[ns]"), **spectra)
    print(f"wrote {path} ({len(df)} rows x {df.shape[1]} cols) and spectra")
    return df


def load_table(out):
    out = Path(out)
    p = out.with_suffix(".parquet")
    df = pd.read_parquet(p) if p.exists() else pd.read_pickle(out.with_suffix(".pkl"))
    sp = dict(np.load(out.parent / (out.name + "_spectra.npz")))
    return df, sp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--end", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--out", required=True, help="output path stem, e.g. tables/E08")
    ap.add_argument("--win", default="10min")
    ap.add_argument("--step", default="5min")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    build(a.start, a.end, a.out, a.win, a.step, a.jobs)


if __name__ == "__main__":
    main()
