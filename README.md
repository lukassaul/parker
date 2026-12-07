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

## Planned

- `parker/events.py`: HCS candidates from sustained B_R reversals, strahl-sense check
  (anti-sunward strahl on both sides = true HCS; flipped = switchback)
- `parker/spectra.py`: sliding Welch PSDs, inertial slope, break frequency, δB/B
- `parker/epoch.py`: superposed-epoch stacking (median/IQR), random-epoch control,
  radial binning/normalization
