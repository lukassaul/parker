"""Download PSP CDF files from NASA SPDF.

Scrapes the SPDF year-directory listings, keeps the highest file version for
each date, and skips files already on disk. Re-running resumes.

Examples
--------
    python3 -m parker.download --start 2021-04-24 --end 2021-05-04
    python3 -m parker.download -p mag_1min qtn spe_pad spi_mom --start 2018-10-01 --end 2025-12-31
    python3 -m parker.download -p mag_full --start 2021-04-28 --end 2021-04-30
    python3 -m parker.download --probe          # list what SPDF actually has
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import DATA_DIR, PRODUCTS, SPDF_ROOT

_session = requests.Session()
_session.headers["User-Agent"] = "parker-psp-analysis/0.1"
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))


def _retry(fn, *args, tries=5, **kw):
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            if i == tries - 1:
                raise
            wait = 5 * 2 ** i
            print(f"    network error ({e.__class__.__name__}), retry in {wait}s", file=sys.stderr)
            time.sleep(wait)


def _listing(url: str) -> list[str]:
    r = _session.get(url, timeout=60)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return sorted(set(re.findall(r'href="([^"?/][^"]*)"', r.text)))


def _vkey(v: str) -> tuple:
    return tuple(int(x) for x in v.split("."))


def remote_files(product: str, start: dt.date, end: dt.date) -> list[tuple[str, str]]:
    """Return [(url, filename)] for the newest version of each file in range."""
    spec = PRODUCTS[product]
    pat = re.compile(re.escape(spec["prefix"]) + r"(\d{8})(\d{2})?_v(\d+(?:\.\d+)*)\.cdf$")
    out = []
    for year in range(start.year, end.year + 1):
        url = f"{SPDF_ROOT}/{spec['path']}/{year}/"
        try:
            names = _retry(_listing, url)
        except Exception as e:
            print(f"  [{product}] listing failed for {url}: {e}", file=sys.stderr)
            continue
        if not names:
            print(f"  [{product}] nothing at {url}  (try --probe)", file=sys.stderr)
            continue
        best: dict[str, tuple[tuple, str]] = {}
        for n in names:
            m = pat.match(n)
            if not m:
                continue
            day = dt.datetime.strptime(m.group(1), "%Y%m%d").date()
            if not (start <= day <= end):
                continue
            key = m.group(1) + (m.group(2) or "")
            v = _vkey(m.group(3))
            if key not in best or v > best[key][0]:
                best[key] = (v, n)
        out += [(url + n, n) for _, (_, n) in sorted(best.items())]
    return out


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with _session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.rename(dest)


def download(products, start, end, data_dir=DATA_DIR, dry_run=False):
    failed = 0
    for p in products:
        files = remote_files(p, start, end)
        print(f"[{p}] {len(files)} files")
        for url, name in files:
            year = re.search(r"_(\d{4})\d{4}(?:\d{2})?_v", name).group(1)
            dest = Path(data_dir) / p / year / name
            # an older version of the same file on disk is superseded
            stem = name.split("_v")[0]
            for old in dest.parent.glob(stem + "_v*.cdf"):
                if old.name != name and not dry_run:
                    old.unlink()
            if dest.exists():
                continue
            print(f"  {name}")
            if not dry_run:
                try:
                    _retry(fetch, url, dest)
                except Exception as e:  # keep going; rerun to retry
                    failed += 1
                    print(f"    FAILED: {e}", file=sys.stderr)
    if failed:
        print(f"{failed} files failed; re-run the same command to retry.", file=sys.stderr)


def probe():
    for sub in ["fields/l2", "fields/l3", "sweap/spe/l3", "sweap/spi/l3"]:
        url = f"{SPDF_ROOT}/{sub}/"
        print(url)
        for n in _listing(url):
            print("   ", n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--products", nargs="+", default=["mag_1min", "qtn", "spe_pad", "spi_mom"],
                    choices=sorted(PRODUCTS))
    ap.add_argument("--start", type=dt.date.fromisoformat)
    ap.add_argument("--end", type=dt.date.fromisoformat)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("-n", "--dry-run", action="store_true")
    ap.add_argument("--probe", action="store_true", help="list SPDF product directories and exit")
    a = ap.parse_args(argv)
    if a.probe:
        return probe()
    if not (a.start and a.end):
        ap.error("--start and --end are required")
    download(a.products, a.start, a.end, a.data_dir, a.dry_run)


if __name__ == "__main__":
    main()
