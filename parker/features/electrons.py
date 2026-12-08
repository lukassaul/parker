"""Strahl and halo features from SPAN-E L3 pitch-angle distributions.

Pitch-angle sectors: parallel PA < 30, antiparallel PA > 150, perpendicular 60-120.
"Strahl end" is whichever of parallel/antiparallel carries more flux.

Strahl sense index at energy E:
    S = sign(<B_R>) * (F_par - F_anti) / (F_par + F_anti)
S > 0: strahl moving anti-sunward (normal, connected); S < 0: sunward (folded field).
"""
from __future__ import annotations

import numpy as np

TARGET_E = (100.0, 300.0, 600.0, 1000.0)


def _half_width(pa, F):
    """Half-width at half-max of the strahl peak, measured from the strahl end [deg]."""
    if F[0] < F[-1]:
        pa, F = 180.0 - pa[::-1], F[::-1]
    bg = np.nanmin(F)
    half = bg + 0.5 * (F[0] - bg)
    below = np.where(F < half)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    return float(np.interp(half, [F[i], F[i - 1]], [pa[i], pa[i - 1]]))


def pad_features(pad: dict, t0, t1, br_sign: float, targets=TARGET_E) -> dict:
    t = pad["time"]
    m = (t >= np.datetime64(t0)) & (t < np.datetime64(t1))
    out = {"spe_n": int(m.sum())}
    if m.sum() == 0:
        return out
    with np.errstate(all="ignore"):
        F = np.nanmean(np.where(pad["eflux"][m] > 0, pad["eflux"][m], np.nan), axis=0)   # (npa, nE)
        E = np.nanmedian(pad["energy"][m], axis=0)
        pa = np.nanmedian(pad["pitch"][m], axis=0)
    par, anti, perp = pa < 30, pa > 150, (pa > 60) & (pa < 120)
    sgn = br_sign if br_sign in (-1.0, 1.0) else 1.0

    widths, logE = [], []
    for Et in targets:
        j = int(np.nanargmin(np.abs(np.log(E / Et))))
        d = F[:, j]
        tag = f"{Et:g}eV"
        out[f"spe_valid_pa_frac_{tag}"] = float(np.isfinite(d).mean())
        fp, fa, fq = np.nanmean(d[par]), np.nanmean(d[anti]), np.nanmean(d[perp])
        out[f"strahl_S_{tag}"] = sgn * (fp - fa) / (fp + fa)
        out[f"strahl_contrast_{tag}"] = max(fp, fa) / fq
        out[f"counterstream_{tag}"] = (min(fp, fa) - fq) / fq
        ok = np.isfinite(d)
        hw = _half_width(pa[ok], d[ok]) if ok.sum() > 4 else np.nan
        out[f"strahl_hw_{tag}"] = hw
        if np.isfinite(hw):
            widths.append(hw); logE.append(np.log(E[j]))
    out["strahl_hw_dlnE"] = float(np.polyfit(logE, widths, 1)[0]) if len(widths) >= 3 else np.nan

    # halo: perpendicular flux spectrum above the core
    fperp = np.nanmean(F[perp], axis=0)
    h = (E > 200) & (E < 2000) & np.isfinite(fperp) & (fperp > 0)
    out["halo_slope"] = float(np.polyfit(np.log(E[h]), np.log(fperp[h]), 1)[0]) if h.sum() >= 3 else np.nan
    j = int(np.nanargmin(np.abs(np.log(E / 500.0))))
    out["halo_perp_500eV"] = float(fperp[j])
    # sunward deficit: anti-strahl side vs perpendicular at ~300 eV
    j = int(np.nanargmin(np.abs(np.log(E / 300.0))))
    fp, fa, fq = np.nanmean(F[par, j]), np.nanmean(F[anti, j]), np.nanmean(F[perp, j])
    out["sunward_deficit_300eV"] = (min(fp, fa) / fq) if fq > 0 else np.nan
    return out
