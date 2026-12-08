"""Magnetic turbulence and wave features for one window of B (RTN).

All functions take a uniformly-resampled (n, 3) array b [nT] in RTN order and
the sample rate fs [Hz].

Conventions
-----------
Reduced magnetic helicity (He et al. 2011, sampling direction R):
    sigma_m(f) = 2 Im(P_TN) / (P_TT + P_NN),   P_TN = <conj(B_T) B_N>
Its sign depends on the sense of B relative to R, so we also report
sigma_m * sign(<B_R>), which is the handedness about the mean field.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.stats import kurtosis

FCI_PER_NT = 0.01525          # proton gyrofrequency [Hz] per nT: e/(2 pi m_p) * 1e-9
FGRID = np.logspace(np.log10(0.02), np.log10(100.0), 31)   # bin edges for stored spectra
FCENT = np.sqrt(FGRID[1:] * FGRID[:-1])


def resample_uniform(t_ns: np.ndarray, b: np.ndarray, max_gap_frac=0.1):
    """Interpolate onto a uniform grid at the median cadence.

    Returns (b_uniform, fs, valid_frac) or (None, nan, valid_frac) if too gappy.
    """
    good = np.isfinite(b).all(1)
    if good.sum() < 64:
        return None, np.nan, good.mean() if len(good) else 0.0
    t = t_ns[good].astype(np.int64)
    dt = np.median(np.diff(t))
    n_expected = (t[-1] - t[0]) / dt + 1
    valid = good.sum() / max(n_expected, 1)
    if valid < 1 - max_gap_frac:
        return None, 1e9 / dt, valid
    tu = np.arange(t[0], t[-1], dt)
    bu = np.column_stack([np.interp(tu, t, b[good, k]) for k in range(3)])
    return bu, 1e9 / dt, min(valid, 1.0)


def _nperseg(n, nseg=8):
    return int(2 ** np.floor(np.log2(max(n // nseg, 16))))


def spectral_matrix(b, fs, nseg=8):
    """f, S (nf, 3, 3) complex: S_ij = <conj(B_i) B_j>, one-sided PSD units [nT^2/Hz].

    Welch with 50% overlap, Hann window, linear detrend per segment; one FFT pass.
    """
    nps = _nperseg(len(b), nseg)
    step = nps // 2
    nwin = (len(b) - nps) // step + 1
    idx = np.arange(nps)[None, :] + step * np.arange(nwin)[:, None]
    seg = b[idx]                                            # (nwin, nps, 3)
    x = np.arange(nps) - (nps - 1) / 2
    seg = seg - seg.mean(1, keepdims=True)
    seg = seg - (x[None, :, None] * (seg * x[None, :, None]).sum(1, keepdims=True) / (x ** 2).sum())
    w = np.hanning(nps)
    X = np.fft.rfft(seg * w[None, :, None], axis=1)        # (nwin, nf, 3)
    S = np.einsum("wfi,wfj->fij", np.conj(X), X) / nwin
    S *= 2.0 / (fs * (w ** 2).sum())
    f = np.fft.rfftfreq(nps, 1 / fs)
    return f[1:-1], S[1:-1]


def logbin(f, y, edges=FGRID):
    idx = np.digitize(f, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for k in range(len(out)):
        m = idx == k
        if m.any():
            out[k] = np.nanmean(y[m])
    return out


def fit_break(f, p, fmin, fmax, min_pts=8):
    """Two power laws in log-log, break by grid search. Returns (alpha_lo, alpha_hi, f_b)."""
    m = (f >= fmin) & (f <= fmax) & (p > 0)
    if m.sum() < 3 * min_pts:
        return np.nan, np.nan, np.nan
    x, y = np.log10(f[m]), np.log10(p[m])
    # log-bin first so high frequencies don't dominate the fit
    e = np.linspace(x[0], x[-1], 41)
    xi, yi = [], []
    for a, b_ in zip(e[:-1], e[1:]):
        s = (x >= a) & (x < b_)
        if s.any():
            xi.append(x[s].mean()); yi.append(y[s].mean())
    x, y = np.array(xi), np.array(yi)
    best = (np.inf, np.nan, np.nan, np.nan)
    for k in range(min_pts, len(x) - min_pts):
        c1 = np.polyfit(x[:k], y[:k], 1)
        c2 = np.polyfit(x[k:], y[k:], 1)
        sse = ((np.polyval(c1, x[:k]) - y[:k]) ** 2).sum() + ((np.polyval(c2, x[k:]) - y[k:]) ** 2).sum()
        if sse < best[0]:
            xb = (c2[1] - c1[1]) / (c1[0] - c2[0]) if c1[0] != c2[0] else x[k]
            best = (sse, c1[0], c2[0], 10 ** np.clip(xb, x[0], x[-1]))
    return best[1], best[2], best[3]


def degree_of_polarization(S):
    """Samson DOP per frequency, 0..1."""
    tr = np.real(np.trace(S, axis1=1, axis2=2))
    tr2 = np.real(np.trace(S @ S, axis1=1, axis2=2))
    return np.sqrt(np.clip((3 * tr2 - tr ** 2) / (2 * tr ** 2), 0, 1))


def k_direction(S):
    """Means (1972) wave-vector direction (unit, sign ambiguous), per frequency."""
    k = np.stack([np.imag(S[:, 1, 2]), np.imag(S[:, 2, 0]), np.imag(S[:, 0, 1])], axis=1)
    return k / np.linalg.norm(k, axis=1, keepdims=True)


def increment_kurtosis(b, fs, lags_s=(0.1, 1.0, 10.0, 60.0)):
    out = {}
    for lag in lags_s:
        n = int(round(lag * fs))
        if n < 1 or n > len(b) // 10:
            out[f"kurt_{lag:g}s"] = np.nan
            continue
        d = b[n:] - b[:-n]
        out[f"kurt_{lag:g}s"] = float(np.mean(kurtosis(d, axis=0, fisher=False)))
    return out


def wave_occupancy(b, fs, fband, sub_s=30.0, sig_thr=0.8, dop_thr=0.7):
    """Fraction of sub-windows holding a coherent circularly polarized wave in fband."""
    n = int(sub_s * fs)
    if n < 64 or len(b) < 2 * n or fband[1] <= fband[0]:
        return np.nan, np.nan
    hits, signs = 0, []
    nsub = len(b) // n
    for i in range(nsub):
        seg = b[i * n:(i + 1) * n]
        f, S = spectral_matrix(seg, fs, nseg=4)
        m = (f >= fband[0]) & (f <= fband[1])
        if not m.any():
            return np.nan, np.nan
        sig = 2 * np.imag(S[m, 1, 2]) / np.real(S[m, 1, 1] + S[m, 2, 2])
        dop = degree_of_polarization(S[m])
        k = np.argmax(np.abs(sig))
        if abs(sig[k]) > sig_thr and dop[k] > dop_thr:
            hits += 1
            signs.append(np.sign(sig[k]))
    return hits / nsub, (np.mean(signs) if signs else np.nan)


def mag_features(b: np.ndarray, fs: float) -> tuple[dict, dict]:
    """Scalar features and binned spectra for one window."""
    B0 = b.mean(0)
    Bmag0 = np.linalg.norm(B0)
    absb = np.linalg.norm(b, axis=1)
    db = b - B0
    fci = FCI_PER_NT * np.mean(absb)
    feats = {
        "fs": fs,
        "dB_over_B": float(np.sqrt((db ** 2).sum(1).mean()) / np.mean(absb)),
        "compressibility": float(np.var(absb) / (db ** 2).sum(1).mean()),
        "B_coherence": float(Bmag0 / np.mean(absb)),   # <|B|> vs |<B>|, low = rotations/switchbacks
        "f_ci": fci,
    }
    feats.update(increment_kurtosis(b, fs))

    f, S = spectral_matrix(b, fs)
    trace = np.real(np.trace(S, axis1=1, axis2=2))
    fmax = min(0.4 * fs, 50.0)
    a_lo, a_hi, fb = fit_break(f, trace, 3 * f[0], fmax)   # lowest Welch bins are noisy
    feats.update(alpha_inertial=a_lo, alpha_kinetic=a_hi, f_break=fb,
                 f_break_over_fci=fb / fci if fci > 0 else np.nan)

    sig = 2 * np.imag(S[:, 1, 2]) / np.real(S[:, 1, 1] + S[:, 2, 2])
    dop = degree_of_polarization(S)
    kd = k_direction(S)
    bhat = B0 / Bmag0
    theta_kb = np.degrees(np.arccos(np.clip(np.abs(kd @ bhat), 0, 1)))
    sgnBR = np.sign(B0[0]) or 1.0

    # ion band: 0.3-30 f_ci (spacecraft frame), clipped to resolvable range
    band = (max(0.3 * fci, f[0]), min(30 * fci, fmax))
    m = (f >= band[0]) & (f <= band[1])
    if m.sum() >= 3:
        k = np.argmax(np.abs(sig[m]))
        feats.update(
            sigma_peak=float(sig[m][k]),
            sigma_peak_b=float(sig[m][k] * sgnBR),
            f_sigma_peak_over_fci=float(f[m][k] / fci),
            dop_at_peak=float(dop[m][k]),
            theta_kB_at_peak=float(theta_kb[m][k]),
            ion_band_power_frac=float(trace[m].sum() / trace[f <= fmax].sum()),
        )
    occ, occ_sign = wave_occupancy(b, fs, band)
    feats.update(wave_occupancy=occ, wave_sign_b=occ_sign * sgnBR if np.isfinite(occ_sign) else np.nan)

    spectra = {"psd_trace": logbin(f, trace), "sigma_m": logbin(f, sig * sgnBR), "dop": logbin(f, dop)}
    return feats, spectra
