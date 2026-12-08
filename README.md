# parker

Parker Solar Probe analysis: superposed-epoch studies of FIELDS magnetometer
data keyed on solar wind conditions. First target: heliospheric current sheet
(HCS) crossings confirmed by the SPAN-E strahl, with B-fluctuation spectra,
δB/B and electron properties stacked across events.

## Setup

No venv needed; install to your user site:

```bash
python3 -m pip install --user -r requirements.txt
# On Debian/Ubuntu 23+ (or Homebrew Python) pip refuses with "externally-managed-environment".
# Then add the flag below. --user keeps it out of the system dirs, so it is safe:
python3 -m pip install --user --break-system-packages -r requirements.txt
```

Data goes in `./data/<product>/<year>/` (override with `PARKER_DATA=/path`).

## Download

```bash
# survey products, whole mission (small: tens of MB per product-year)
python3 -m parker.download -p mag_1min qtn spe_pad spi_mom --start 2018-10-01 --end 2025-12-31

# full-rate fluxgate for spectra (LARGE, ~GB/day in encounter): pull encounters only
python3 -m parker.download -p mag_full --start 2021-04-24 --end 2021-05-04

python3 -m parker.download --probe      # show SPDF directory names if a product 404s
python3 -m parker.download -n ...       # dry run
```

Re-running skips existing files, replaces superseded versions and retries failures.

| key | instrument | contents |
|---|---|---|
| `mag_1min` | FIELDS MAG L2 | B RTN, 1 min |
| `mag_4sa` | FIELDS MAG L2 | B RTN, 4 samples per NY cycle (~4.6 Sa/s) |
| `mag_full` | FIELDS MAG L2 | B RTN, full rate (up to ~293 Sa/s), 6 h files |
| `qtn` | FIELDS RFS L3 | QTN electron density, core T_e |
| `spe_pad` | SWEAP SPAN-E L3 | electron pitch-angle distributions (strahl) |
| `spi_mom` | SWEAP SPAN-i L3 | proton moments, heliocentric distance |

## Loading

```python
from parker import io
b   = io.load_mag("2021-04-28", "2021-04-30")                 # 1 min
bf  = io.load_mag("2021-04-28", "2021-04-29", "mag_full")
qtn = io.load_qtn("2021-04-28", "2021-04-30")
spi = io.load_spi("2021-04-28", "2021-04-30")
pad = io.load_spe_pad("2021-04-28", "2021-04-30")
```

## Feature table (agnostic anomaly search)

One row per window (default 10 min, 5 min step). Days run independently.

```bash
python3 -m parker.build --start 2021-04-24 --end 2021-05-04 --out tables/E08 --jobs 8
```

Writes `tables/E08.parquet` (about 70 scalar columns) and `tables/E08_spectra.npz`
(binned trace PSD, $\sigma_m$, DOP per window on a fixed 0.02–100 Hz log grid).
Full-rate MAG takes about 1 min per day per core. Falls back to `mag_4sa` / `mag_1min` when full rate is missing
(`fs` and `mag_product` columns record which was used).

| group | columns |
|---|---|
| context | `r_AU VR VT VN n_p T_p n_e T_e n_e_r2 B B_r2 BR_over_B theta_BR polarity frac_BR_reversed beta_p beta_e V_A M_A` |
| turbulence | `dB_over_B compressibility B_coherence alpha_inertial alpha_kinetic f_break f_break_over_fci kurt_{0.1,1,10,60}s` |
| waves | `sigma_peak sigma_peak_b f_sigma_peak_over_fci dop_at_peak theta_kB_at_peak ion_band_power_frac wave_occupancy wave_sign_b` |
| strahl | `strahl_S_* strahl_contrast_* counterstream_* strahl_hw_* strahl_hw_dlnE` at 100/300/600/1000 eV |
| halo | `halo_slope halo_perp_500eV sunward_deficit_300eV` |
| instrument | `fs mag_product mag_valid_frac spe_n spe_valid_pa_frac_*` |

`*_b` columns are multiplied by sign(B_R), i.e. handedness about the mean field.
Wave band is 0.3–30 $f_{ci}$ in the spacecraft frame; `wave_occupancy` is the fraction of 30 s
sub-windows with $|\sigma_m| > 0.8$ and DOP > 0.7 there.

```python
from parker.build import load_table
df, spectra = load_table("tables/E08")
```

## Quick look

```bash
python3 -m parker.quicklook 2021-04-28T09:00 2021-04-28T12:00     # -> figures/ql_*.png
```

B RTN, PSD / $\sigma_m$ / DOP spectrograms with $f_{ci}$ overlaid, strahl pitch-angle spectrogram, $n_e$ and $V_R$.

## Anomaly scoring

```bash
python3 -m parker.anomaly tables/E08 --describe                 # coverage + feature percentiles
python3 -m parker.anomaly tables/E08 --top 25 --quicklook 10    # scores, top events, plots
```

Each feature is modelled given context ($r$, $V_R$, $n r^2$, $T_p$, $\theta_{BR}$, polarity, $B r^2$, $\beta_p$, $M_A$)
with quantile gradient boosting, cross-fitted over 6 h blocks so residuals are out-of-sample:
$z_k = (y_k - q_{50}) / \tfrac12(q_{84} - q_{16})$. Scores: `z_max`, robust Mahalanobis `mahal`,
`iforest`, rolling-correlation breaks `corr_*`, combined `rank_score`. Output CSV has every $z_k$.

## Next

- anomaly-triggered superposed epochs
- instrument flags: SPAN-E heat-shield blockage, roll maneuvers, MAG range changes
- SCM / DFB wave spectra for the whistler band
