"""Solar wind context per window: the variables anomalies are conditioned on."""
from __future__ import annotations

import numpy as np
import pandas as pd

MU0 = 4e-7 * np.pi
MP = 1.67262192e-27
QE = 1.602176634e-19


def window_median(df: pd.DataFrame | None, t0, t1) -> dict:
    if df is None or df.empty:
        return {}
    s = df.loc[t0:t1 - pd.Timedelta(1, "ns")]
    return {} if s.empty else s.median(numeric_only=True).to_dict()


def context_features(spi, qtn, b_mean_rtn, babs, br_frac_reversed) -> dict:
    """spi/qtn: dicts of window medians; b_mean_rtn: <B> [nT]; babs: <|B|> [nT]."""
    c = {}
    c["r_AU"] = spi.get("r", np.nan)
    for k in ("VR", "VT", "VN"):
        c[k] = spi.get(k, np.nan)
    c["n_p"] = spi.get("n", np.nan)
    c["T_p"] = spi.get("T", np.nan)
    c["n_e"] = qtn.get("ne", np.nan)
    c["T_e"] = qtn.get("Te", np.nan)
    r = c["r_AU"]
    c["n_e_r2"] = c["n_e"] * r ** 2
    c["B_r2"] = babs * r ** 2
    c["B"] = babs
    c["BR_over_B"] = b_mean_rtn[0] / babs
    c["theta_BR"] = float(np.degrees(np.arccos(np.clip(abs(b_mean_rtn[0]) / np.linalg.norm(b_mean_rtn), 0, 1))))
    c["polarity"] = float(np.sign(b_mean_rtn[0]))
    c["frac_BR_reversed"] = br_frac_reversed
    pB = (babs * 1e-9) ** 2 / (2 * MU0)
    n = c["n_e"] if np.isfinite(c["n_e"]) else c["n_p"]
    c["beta_p"] = c["n_p"] * 1e6 * c["T_p"] * QE / pB
    c["beta_e"] = c["n_e"] * 1e6 * c["T_e"] * QE / pB
    vA = babs * 1e-9 / np.sqrt(MU0 * n * 1e6 * MP) / 1e3 if np.isfinite(n) and n > 0 else np.nan
    c["V_A"] = vA
    c["M_A"] = abs(c["VR"]) / vA if np.isfinite(vA) else np.nan
    return c
