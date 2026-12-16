"""
06_thermal_zones.py | Riyadh SUHI | Phase 4, task 4.1 (D-24, D-33)

Normalised UHI index and thermal zones for every summer 1989-2025 (Landsat LST_ged, 30 m).
  N_t(x) = (LST_t(x) - mean_t) / sd_t, mean and sd over the valid AOI pixels of summer t
  zones from thermal_zones.breaks_sd [-2, -1, 0, 1, 2] -> six zones:
    1 extreme cool (N < -2), 2 strong cool (-2 to -1), 3 weak cool (-1 to 0),
    4 weak hot (0 to 1), 5 strong hot (1 to 2), 6 extreme hot (N >= 2)
Valid pixel: inside the AOI (finite LST) and n_valid >= lst.min_valid_obs_per_pixel (D-24).
Zone maps are not written for lst.exclude_from_per_pixel (2003, 2010, D-24); their zone areas are
still tabulated and flagged.

Inputs:  data/interim/LST_Landsat/lst_summer_<YEAR>.tif (bands LST_ged, LST_ndvi, ST_c2, n_valid)
Outputs: thermal_zones.zone_dir/zones_<YEAR>.tif (uint8, 0 = no data)
         outputs/tables/T_zone_areas.csv (one row per year and zone)
Run:  python src/python/06_thermal_zones.py [--root DIR] [--years 1989 2025 ...]
Needs numpy, pandas, rasterio, pyyaml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))


def main():
    lst_cfg, tz = CFG["lst"], CFG["thermal_zones"]
    y0, y1 = lst_cfg["years"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--years", type=int, nargs="*", default=list(range(y0, y1 + 1)))
    a = ap.parse_args()
    root = Path(a.root)
    breaks = tz["breaks_sd"]
    names = tz["zone_names"]
    assert len(names) == len(breaks) + 1
    px_km2 = CFG["landsat"]["scale_m"] ** 2 / 1e6
    zdir = root / tz["zone_dir"]
    zdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for y in a.years:
        f = root / lst_cfg["landsat_dir"] / f"lst_summer_{y}.tif"
        with rasterio.open(f) as r:
            lst = r.read(1).astype(np.float64)
            nv = r.read(4)
            prof = r.profile
        aoi = np.isfinite(lst)
        valid = aoi & (nv >= lst_cfg["min_valid_obs_per_pixel"])
        mu, sd = lst[valid].mean(), lst[valid].std(ddof=0)
        nidx = np.full(lst.shape, np.nan)
        nidx[valid] = (lst[valid] - mu) / sd
        zone = np.zeros(lst.shape, np.uint8)
        zone[valid] = np.digitize(nidx[valid], breaks) + 1          # 1..6
        mapped = y not in lst_cfg["exclude_from_per_pixel"]
        if mapped:
            p = dict(prof, count=1, dtype="uint8", nodata=0, compress="lzw")
            with rasterio.open(zdir / f"zones_{y}.tif", "w", **p) as w:
                w.write(zone, 1)
                w.set_band_description(1, "thermal_zone")
        nvalid = int(valid.sum())
        for k, nm in enumerate(names, start=1):
            nk = int((zone == k).sum())
            rows.append(dict(year=y, zone=k, zone_name=nm, km2=nk * px_km2, share_pct=100 * nk / nvalid,
                             lst_mean_C=mu, lst_sd_C=sd, valid_km2=nvalid * px_km2,
                             aoi_valid_pct=100 * nvalid / aoi.sum(), zone_map_written=mapped,
                             incomplete_year=y in lst_cfg["incomplete_years"],
                             thin_year=y in lst_cfg["thin_years"]))
        print(f"{y}: mean {mu:.2f} C, sd {sd:.2f} C, valid {100 * nvalid / aoi.sum():.1f}% of AOI, "
              f"map {'written' if mapped else 'not written (D-24)'}")

    t = pd.DataFrame(rows)
    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "T_zone_areas.csv", index=False)
    pd.set_option("display.width", 160)
    print(t.pivot(index="year", columns="zone_name", values="share_pct")[names].round(2).to_string())


if __name__ == "__main__":
    main()
