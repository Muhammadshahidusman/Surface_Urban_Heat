"""
07_suhi_series.py | Riyadh SUHI | Phase 4, task 4.2 (D-24, D-30, D-31, D-33)

Surface urban heat island intensity, built-up minus rural reference, for every summer:
  Landsat day (about 10:00 local), 1989-2025, 30 m
  MODIS Aqua day (13:30) and night (01:30), 2003-2025, 1 km
Built-up for year t: corrected map (lulc.analysis_map, D-30) of the latest epoch at or before t
(suhi.builtup_epoch_rule = latest_at_or_before): 1989-2000 -> 1989, 2001-2012 -> 2001,
2013-2024 -> 2013, 2025 -> 2025.
Reference: suhi.reference_zone_map (stable-barren ring, D-31).
Landsat: valid pixels have n_valid >= lst.min_valid_obs_per_pixel (D-24), on both sides.
  suhi_all  = mean LST of built-up pixels - mean LST of reference pixels
  suhi_core = the same, using only pixels whose suhi.core_kernel x core_kernel neighbourhood is
              all built-up (or all reference): robustness check against edge pixels
MODIS: 30 m maps aggregated to the 1 km MODIS cells (pixel-centre binning, as in
  04_lst_validation.landsat_to_modis); urban cell = built-up share >= suhi.modis_urban_min_share,
  reference cell = reference share >= suhi.modis_ref_min_share.

Inputs:  data/interim/LST_Landsat/lst_summer_<YEAR>.tif, data/interim/LST_MODIS/modis_{day,night}_<YEAR>.tif,
         data/processed/lulc_<TAG>_tc.tif, data/processed/suhi_reference_zone.tif
Outputs: outputs/tables/T_suhi_series.csv (one row per year)
         with --fixed-epoch E: outputs/tables/T_suhi_series_fixed<E>.csv, the same series with the
         corrected map of epoch E used for every year (task 4.3 sensitivity, suhi.fixed_map_sensitivity_epochs)
Run:  python src/python/07_suhi_series.py [--root DIR] [--years 1989 2025 ...] [--fixed-epoch 2013]
Needs numpy, pandas, scipy, rasterio, pyyaml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def epoch_for(year, epochs):
    e = [x for x in epochs if x <= year]
    assert e, f"no epoch at or before {year}"
    return max(e)


def share_to_cells(mask, tr30, tr1k, shape1k):
    """Share of each 1 km cell covered by True pixels of a 30 m mask (pixel-centre binning)."""
    rows, cols = mask.shape
    xc = tr30.c + (np.arange(cols) + 0.5) * tr30.a
    yc = tr30.f + (np.arange(rows) + 0.5) * tr30.e
    mc = np.floor((xc - tr1k.c) / tr1k.a).astype(int)
    mr = np.floor((yc - tr1k.f) / tr1k.e).astype(int)
    okc, okr = (mc >= 0) & (mc < shape1k[1]), (mr >= 0) & (mr < shape1k[0])
    idx = mr[:, None] * shape1k[1] + mc[None, :]
    inside = okr[:, None] & okc[None, :]
    n = np.bincount(idx[inside & mask], minlength=shape1k[0] * shape1k[1])
    expected = (tr1k.a / tr30.a) * (tr1k.e / tr30.e)
    return (n / expected).reshape(shape1k)


def read1(path, band=1):
    with rasterio.open(path) as r:
        return r.read(band).astype(np.float64), r.transform, r.shape


def main():
    lc, su, lst_cfg, mo = CFG["lulc"], CFG["suhi"], CFG["lst"], CFG["modis"]
    y0, y1 = lst_cfg["years"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--years", type=int, nargs="*", default=list(range(y0, y1 + 1)))
    ap.add_argument("--fixed-epoch", type=int, default=None, choices=lc["epochs"])
    a = ap.parse_args()
    root = Path(a.root)
    assert su["builtup_epoch_rule"] == "latest_at_or_before", su["builtup_epoch_rule"]
    bu_code = {v: int(k) for k, v in lc["classes"].items()}["built_up"]
    k = su["core_kernel"]

    ref, tr30, _ = read1(root / su["reference_zone_map"])
    ref = ref == 1
    ref_core = ndi.minimum_filter(ref.astype(np.uint8), size=k, mode="constant", cval=0) == 1
    built, built_core = {}, {}
    for e in lc["epochs"]:
        m, _, _ = read1(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[e]}_{e}"))
        built[e] = m == bu_code
        built_core[e] = ndi.minimum_filter(built[e].astype(np.uint8), size=k, mode="constant", cval=0) == 1
    mcache = {}

    rows = []
    for y in a.years:
        e = a.fixed_epoch if a.fixed_epoch else epoch_for(y, lc["epochs"])
        f = root / lst_cfg["landsat_dir"] / f"lst_summer_{y}.tif"
        with rasterio.open(f) as r:
            lst = r.read(1).astype(np.float64)
            nv = r.read(4)
            assert r.transform == tr30, f"{f}: grid differs from the LULC grid"
        valid = np.isfinite(lst) & (nv >= lst_cfg["min_valid_obs_per_pixel"])
        row = dict(year=y, builtup_epoch=e)
        for tag, b, rf in (("all", built[e], ref), ("core", built_core[e], ref_core)):
            lb, lr = lst[b & valid], lst[rf & valid]
            row.update({f"landsat_builtup_C_{tag}": lb.mean(), f"landsat_ref_C_{tag}": lr.mean(),
                        f"landsat_suhi_C_{tag}": lb.mean() - lr.mean(),
                        f"landsat_builtup_px_{tag}": int(lb.size), f"landsat_ref_px_{tag}": int(lr.size)})
        if mo["years"][0] <= y <= mo["years"][1]:
            for part in ("day", "night"):
                fm = root / mo["dir"] / f"modis_{part}_{y}.tif"
                if not fm.exists():
                    continue
                v, tr1k, sh = read1(fm)
                if e not in mcache:
                    mcache[e] = (share_to_cells(built[e], tr30, tr1k, sh), share_to_cells(ref, tr30, tr1k, sh))
                sb, sr = mcache[e]
                ok = np.isfinite(v) & (v != 0)
                ub, ur = ok & (sb >= su["modis_urban_min_share"]), ok & (sr >= su["modis_ref_min_share"])
                row.update({f"modis_{part}_builtup_C": v[ub].mean(), f"modis_{part}_ref_C": v[ur].mean(),
                            f"modis_{part}_suhi_C": v[ub].mean() - v[ur].mean(),
                            f"modis_{part}_builtup_cells": int(ub.sum()), f"modis_{part}_ref_cells": int(ur.sum())})
        row.update(incomplete_year=y in lst_cfg["incomplete_years"], thin_year=y in lst_cfg["thin_years"])
        rows.append(row)
        print(f"{y} (built-up {e}): Landsat SUHI {row['landsat_suhi_C_all']:+.2f} C (core "
              f"{row['landsat_suhi_C_core']:+.2f})"
              + (f", MODIS day {row['modis_day_suhi_C']:+.2f}, night {row['modis_night_suhi_C']:+.2f}"
                 if "modis_day_suhi_C" in row and "modis_night_suhi_C" in row else ""))

    t = pd.DataFrame(rows)
    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)
    name = f"T_suhi_series_fixed{a.fixed_epoch}.csv" if a.fixed_epoch else "T_suhi_series.csv"
    t.to_csv(out / name, index=False)
    print("wrote", out / name)


if __name__ == "__main__":
    main()
