"""Paths and data product definitions."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("PARKER_DATA", Path(__file__).resolve().parents[1] / "data"))
SPDF_ROOT = "https://spdf.gsfc.nasa.gov/pub/data/psp"

# path: directory under SPDF_ROOT (year subdirs below it)
# prefix: filename up to the date token, i.e. <prefix>YYYYMMDD[HH]_vX.cdf
# If SPDF renames a directory, fix it here (`python -m parker.download --probe`).
PRODUCTS = {
    # FIELDS fluxgate, RTN
    "mag_1min": dict(path="fields/l2/mag_rtn_1min", prefix="psp_fld_l2_mag_rtn_1min_", hourly=False),
    "mag_4sa":  dict(path="fields/l2/mag_rtn_4_per_cycle", prefix="psp_fld_l2_mag_rtn_4_sa_per_cyc_", hourly=False),
    "mag_full": dict(path="fields/l2/mag_rtn", prefix="psp_fld_l2_mag_rtn_", hourly=True),   # 6 h files, large
    # FIELDS/RFS quasi-thermal noise: n_e, T_e
    "qtn":      dict(path="fields/l3/sqtn_rfs_v1v2", prefix="psp_fld_l3_sqtn_rfs_v1v2_", hourly=False),
    # SWEAP SPAN-E electron pitch-angle distributions
    "spe_pad":  dict(path="sweap/spe/l3/spe_sf0_pad", prefix="psp_swp_spe_sf0_l3_pad_", hourly=False),
    # SWEAP SPAN-i proton moments (also carries SUN_DIST)
    "spi_mom":  dict(path="sweap/spi/l3/spi_sf00_l3_mom", prefix="psp_swp_spi_sf00_l3_mom_", hourly=False),
}
