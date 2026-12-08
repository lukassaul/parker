"""Read downloaded CDFs into pandas / numpy.

Variable names follow the current SPDF releases; each loader tries a few
candidates and, if none match, raises with the list of variables in the file
so the fix is a one-line edit.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import cdflib
import numpy as np
import pandas as pd

from .config import DATA_DIR

FILL_THRESHOLD = -1e30


def files_in_range(product, start, end, data_dir=DATA_DIR) -> list[Path]:
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    out = []
    for f in sorted(Path(data_dir, product).rglob("*.cdf")):
        m = re.search(r"_(\d{8})(?:\d{2})?_v", f.name)
        if m and start <= dt.datetime.strptime(m.group(1), "%Y%m%d").date() <= end:
            out.append(f)
    return out


def _zvars(cdf):
    info = cdf.cdf_info()
    return list(getattr(info, "zVariables", None) or info["zVariables"])


def _pick(cdf, candidates, path):
    names = _zvars(cdf)
    for c in candidates:
        if c in names:
            return c
    raise KeyError(f"none of {candidates} in {path.name}; variables: {names}")


def _clean(a):
    a = np.asarray(a, dtype=float)
    a[a < FILL_THRESHOLD] = np.nan
    return a


def _read(files, spec: dict, epoch_candidates):
    """spec: {out_name: [candidate var names]} -> (times, {out_name: array})"""
    times, cols = [], {k: [] for k in spec}
    for f in files:
        cdf = cdflib.CDF(str(f))
        ep = _pick(cdf, epoch_candidates, f)
        t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget(ep)), dtype="datetime64[ns]")
        times.append(t)
        for k, cands in spec.items():
            cols[k].append(_clean(cdf.varget(_pick(cdf, cands, f))))
    if not times:
        raise FileNotFoundError("no files in range; run parker.download first")
    t = np.concatenate(times)
    data = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    order = np.argsort(t, kind="stable")
    keep = np.r_[True, np.diff(t[order]) > np.timedelta64(0)]
    idx = order[keep]
    return t[idx], {k: v[idx] for k, v in data.items()}


def load_mag(start, end, product="mag_1min", data_dir=DATA_DIR) -> pd.DataFrame:
    """B in RTN [nT]: columns BR, BT, BN, B."""
    suffix = {"mag_1min": "_1min", "mag_4sa": "_4_Sa_per_Cyc", "mag_full": ""}[product]
    t, d = _read(files_in_range(product, start, end, data_dir),
                 {"B": [f"psp_fld_l2_mag_RTN{suffix}", "psp_fld_l2_mag_RTN"]},
                 [f"epoch_mag_RTN{suffix}", "epoch_mag_RTN"])
    b = d["B"]
    df = pd.DataFrame(b[:, :3], index=pd.DatetimeIndex(t, name="time"), columns=["BR", "BT", "BN"])
    df["B"] = np.sqrt((b[:, :3] ** 2).sum(1))
    return df.loc[start:end]


def load_qtn(start, end, data_dir=DATA_DIR) -> pd.DataFrame:
    """QTN electron density [cm^-3] and core temperature [eV]."""
    t, d = _read(files_in_range("qtn", start, end, data_dir),
                 {"ne": ["electron_density"],
                  "Te": ["electron_core_temperature", "electron_temperature"]},
                 ["Epoch", "epoch"])
    return pd.DataFrame(d, index=pd.DatetimeIndex(t, name="time")).loc[start:end]


def load_spi(start, end, data_dir=DATA_DIR) -> pd.DataFrame:
    """SPAN-i proton moments: n [cm^-3], VR/VT/VN [km/s], T [eV], r [AU]."""
    t, d = _read(files_in_range("spi_mom", start, end, data_dir),
                 {"n": ["DENS"], "V": ["VEL_RTN_SUN", "VEL_RTN"], "T": ["TEMP"],
                  "r_km": ["SUN_DIST"]},
                 ["Epoch"])
    df = pd.DataFrame({"n": d["n"], "VR": d["V"][:, 0], "VT": d["V"][:, 1], "VN": d["V"][:, 2],
                       "T": d["T"], "r": d["r_km"] / 1.495978707e8},
                      index=pd.DatetimeIndex(t, name="time"))
    return df.loc[start:end]


def load_spe_pad(start, end, data_dir=DATA_DIR) -> dict:
    """SPAN-E pitch-angle distributions.

    Returns dict with time (nt,), eflux (nt, npa, nE), pitch (nt, npa) [deg], energy (nt, nE) [eV].
    """
    t, d = _read(files_in_range("spe_pad", start, end, data_dir),
                 {"eflux": ["EFLUX_VS_PA_E"], "pitch": ["PITCHANGLE"], "energy": ["ENERGY_VALS"]},
                 ["Epoch"])
    m = (t >= np.datetime64(pd.Timestamp(start))) & (t <= np.datetime64(pd.Timestamp(end)))
    return {"time": t[m], **{k: v[m] for k, v in d.items()}}


def radial_distance(index, start=None, end=None, data_dir=DATA_DIR) -> pd.Series:
    """Heliocentric distance [AU] interpolated onto `index`, from SPAN-i SUN_DIST."""
    start = start or index[0]
    end = end or index[-1]
    r = load_spi(start, end, data_dir)["r"].dropna()
    x = r.index.as_unit("ns").asi8
    return pd.Series(np.interp(pd.DatetimeIndex(index).as_unit("ns").asi8, x, r.values), index=index, name="r")
