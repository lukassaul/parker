"""Quick-look plot for vetting an interval.

    python3 -m parker.quicklook 2021-04-28T09:00 2021-04-28T12:00
    python3 -m parker.quicklook 2021-04-28T09:00 2021-04-28T12:00 --out figures/ql.png --seg 20

Panels: B RTN + |B|, trace PSD spectrogram, reduced magnetic helicity
sigma_m(f,t) (signed by B_R, so color = handedness about B), degree of
polarization, SPAN-E pitch-angle spectrogram at ~300 eV, QTN n_e and SPAN-i V_R.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import io
from .build import _load_b, _try
from .features import mag as fmag


def sliding_spectra(b: pd.DataFrame, seg_s=20.0, step_s=None):
    step_s = step_s or seg_s / 2
    tns = b.index.as_unit("ns").asi8
    arr = b[["BR", "BT", "BN"]].to_numpy()
    t, P, SIG, DOP, f_out = [], [], [], [], None
    start, stop = tns[0], tns[-1]
    for s in np.arange(start, stop - seg_s * 1e9, step_s * 1e9):
        i0, i1 = np.searchsorted(tns, [s, s + seg_s * 1e9])
        bu, fs, _ = fmag.resample_uniform(tns[i0:i1], arr[i0:i1])
        if bu is None:
            continue
        f, S = fmag.spectral_matrix(bu, fs, nseg=4)
        if f_out is None:
            f_out = f
        if len(f) != len(f_out):
            continue
        sgn = np.sign(bu[:, 0].mean()) or 1.0
        P.append(np.real(np.trace(S, axis1=1, axis2=2)))
        SIG.append(sgn * 2 * np.imag(S[:, 1, 2]) / np.real(S[:, 1, 1] + S[:, 2, 2]))
        DOP.append(fmag.degree_of_polarization(S))
        t.append(pd.Timestamp(s + seg_s * 5e8))
    return pd.DatetimeIndex(t), f_out, np.array(P), np.array(SIG), np.array(DOP)


def quicklook(t0, t1, out=None, seg_s=20.0):
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    b, prod = _load_b(t0, t1, ("mag_full", "mag_4sa", "mag_1min"))
    if b is None:
        raise SystemExit("no magnetometer data for this interval")
    pad = _try(io.load_spe_pad, t0, t1)
    qtn = _try(io.load_qtn, t0, t1)
    spi = _try(io.load_spi, t0, t1)

    fig, ax = plt.subplots(6, 1, figsize=(12, 14), sharex=True, constrained_layout=True)
    dec = max(len(b) // 20000, 1)
    bd = b.iloc[::dec]
    for c, col in zip(("BR", "BT", "BN"), ("C0", "C1", "C2")):
        ax[0].plot(bd.index, bd[c], col, lw=0.6, label=c)
    ax[0].plot(bd.index, bd["B"], "k", lw=0.6, label="|B|")
    ax[0].set_ylabel(f"B [nT]\n({prod})")
    ax[0].legend(ncol=4, loc="upper right", fontsize=8)

    if prod != "mag_1min":
        t, f, P, SIG, DOP = sliding_spectra(b, seg_s)
        if len(t):
            fci = fmag.FCI_PER_NT * b["B"].resample(f"{seg_s}s").mean().reindex(t, method="nearest")
            im = ax[1].pcolormesh(t, f, np.log10(P.T), shading="nearest", cmap="viridis")
            fig.colorbar(im, ax=ax[1], label="log10 PSD [nT²/Hz]")
            im = ax[2].pcolormesh(t, f, SIG.T, shading="nearest", cmap="RdBu_r", vmin=-1, vmax=1)
            fig.colorbar(im, ax=ax[2], label=r"$\sigma_m \cdot \mathrm{sgn}(B_R)$")
            im = ax[3].pcolormesh(t, f, DOP.T, shading="nearest", cmap="magma", vmin=0, vmax=1)
            fig.colorbar(im, ax=ax[3], label="DOP")
            for a in ax[1:4]:
                a.set_yscale("log")
                a.set_ylabel("f [Hz]")
                a.plot(fci.index, fci.values, "w--", lw=0.8)
            ax[1].set_title("dashed: $f_{ci}$", fontsize=8, loc="right")

    if pad is not None and len(pad["time"]):
        j = int(np.nanargmin(np.abs(np.log(np.nanmedian(pad["energy"], 0) / 300.0))))
        Z = np.log10(np.where(pad["eflux"][:, :, j] > 0, pad["eflux"][:, :, j], np.nan))
        pa = np.nanmedian(pad["pitch"], 0)
        im = ax[4].pcolormesh(pad["time"], pa, Z.T, shading="nearest", cmap="jet")
        fig.colorbar(im, ax=ax[4], label="log10 eflux")
        ax[4].set_ylabel("PA [deg]\n~300 eV")
        ax[4].set_ylim(0, 180)

    if qtn is not None:
        ax[5].plot(qtn.index, qtn["ne"], "k", lw=0.8, label="$n_e$ (QTN)")
        ax[5].set_ylabel(r"$n_e$ [cm$^{-3}$]")
    if spi is not None:
        a2 = ax[5].twinx()
        a2.plot(spi.index, spi["VR"], "C3", lw=0.8)
        a2.set_ylabel("$V_R$ [km/s]", color="C3")
    ax[0].set_title(f"PSP {t0} – {t1}")
    out = Path(out or f"figures/ql_{t0:%Y%m%dT%H%M}_{t1:%Y%m%dT%H%M}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("t0")
    ap.add_argument("t1")
    ap.add_argument("--out")
    ap.add_argument("--seg", type=float, default=20.0, help="spectrogram segment length [s]")
    a = ap.parse_args(argv)
    quicklook(a.t0, a.t1, a.out, a.seg)


if __name__ == "__main__":
    main()
