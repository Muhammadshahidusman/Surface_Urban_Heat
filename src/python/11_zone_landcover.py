"""
11_zone_landcover.py | Riyadh SUHI | Phase 4, task 4.6 (D-13 item 4, D-33, D-37)

Thermal zones against land cover, three ways:
  1. composition: cross-tabulation of zones (06_thermal_zones.py) and corrected land cover
     (lulc.analysis_map) in each epoch year: km2, share of each zone by class, share of each class by zone
  2. spatial (inference): Spearman correlation across square cells (zone_correlation.cell_sizes_m) of
     class fraction against hot-zone share, cool-zone share and mean normalised index, per epoch.
     p-values are reported for every scale but should be used at zone_correlation.inference_cell_m
     (5 km >= 2 x the local LST range, D-32); 1 km cells are spatially dependent and descriptive only
  3. temporal (descriptive, plan task 4.6): Spearman and Pearson correlation across years of AOI zone
     shares (T_zone_areas.csv) with AOI class fractions, (a) at the four epoch years (n = 4) and
     (b) over 1989-2025 with the class fraction of the latest epoch at or before each year (D-33 rule,
     step series). Neither supports inference: n = 4, and the step series repeats values.

Cells: pixel-centre binning into cells of exact size from the grid origin; a cell is used when at least
zone_correlation.min_cell_valid_fraction of its nominal 30 m pixels are valid (zone > 0 and classified).
Normalised index recomputed as in 06_thermal_zones.py (n_valid >= 2, AOI mean and sd of the summer).

Outputs (paths.tables): T_zone_composition.csv, T_zone_correlation.csv
Run:  python src/python/11_zone_landcover.py [--root DIR]
Needs numpy, pandas, scipy, rasterio, pyyaml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def cell_index(shape, res, cell):
    rows, cols = shape
    cr = (np.arange(rows) * res + res / 2) // cell
    cc = (np.arange(cols) * res + res / 2) // cell
    ncols = int(cc.max()) + 1
    return (cr[:, None] * ncols + cc[None, :]).astype(np.int64), int(cr.max() + 1) * ncols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    lc, tz, zc, ls = CFG["lulc"], CFG["thermal_zones"], CFG["zone_correlation"], CFG["lst"]
    res = CFG["landsat"]["scale_m"]
    px_km2 = res ** 2 / 1e6
    codes = {v: int(k) for k, v in lc["classes"].items()}
    znames = tz["zone_names"]
    tab = root / CFG["paths"]["tables"]

    comp, corr = [], []
    for e in lc["epochs"]:
        with rasterio.open(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[e]}_{e}")) as r:
            lu = r.read(1)
        with rasterio.open(root / tz["zone_dir"] / f"zones_{e}.tif") as r:
            zn = r.read(1)
        with rasterio.open(root / ls["landsat_dir"] / f"lst_summer_{e}.tif") as r:
            lst, nv = r.read(1).astype(np.float64), r.read(4)
        valid = (zn > 0) & (lu > 0)
        ok = np.isfinite(lst) & (nv >= ls["min_valid_obs_per_pixel"])
        nidx = (lst - lst[ok].mean()) / lst[ok].std()

        # 1. composition
        for k, zname in enumerate(znames, start=1):
            zk = valid & (zn == k)
            for c in zc["classes"]:
                both = zk & (lu == codes[c])
                comp.append(dict(year=e, zone=k, zone_name=zname, lulc_class=c, km2=both.sum() * px_km2,
                                 pct_of_zone=100 * both.sum() / max(zk.sum(), 1),
                                 pct_of_class=100 * both.sum() / max((valid & (lu == codes[c])).sum(), 1)))

        # 2. spatial correlation over cells
        for cell in zc["cell_sizes_m"]:
            idx, ncell = cell_index(lu.shape, res, cell)
            v = valid.ravel()
            iv = idx.ravel()[v]
            nvld = np.bincount(iv, minlength=ncell)
            use = nvld >= zc["min_cell_valid_fraction"] * (cell / res) ** 2
            def frac(mask):
                return np.bincount(iv, weights=mask.ravel()[v].astype(float), minlength=ncell)[use] / nvld[use]
            targets = {"hot_zone_share": frac(np.isin(zn, tz["hot_zones"])),
                       "cool_zone_share": frac(np.isin(zn, tz["cool_zones"])),
                       "mean_normalised_index": np.bincount(iv, weights=np.nan_to_num(nidx.ravel()[v]),
                                                            minlength=ncell)[use] / nvld[use]}
            for c in zc["classes"]:
                fc = frac(lu == codes[c])
                for tname, tv in targets.items():
                    rho, p = stats.spearmanr(fc, tv)
                    corr.append(dict(analysis="spatial", year=e, cell_m=cell, n=int(use.sum()), lulc_class=c,
                                     target=tname, method="spearman", r=rho, p=p,
                                     for_inference=cell == zc["inference_cell_m"]))
        print(f"{e}: composition and spatial correlation done")

    # 3. temporal (descriptive)
    za = pd.read_csv(tab / "T_zone_areas.csv")
    za["group"] = np.where(za.zone.isin(tz["hot_zones"]), "hot_zone_share",
                           np.where(za.zone.isin(tz["cool_zones"]), "cool_zone_share", None))
    shares = za.dropna(subset=["group"]).groupby(["year", "group"]).share_pct.sum().unstack()
    for z in range(1, len(znames) + 1):
        shares[f"share_{znames[z - 1]}"] = za[za.zone == z].set_index("year").share_pct
    cfrac = {}
    for e in lc["epochs"]:
        with rasterio.open(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[e]}_{e}")) as r:
            lu = r.read(1)
        cfrac[e] = {c: (lu == codes[c]).sum() / (lu > 0).sum() * 100 for c in zc["classes"]}
    yrs = shares.index.values
    step = pd.DataFrame([cfrac[max(x for x in lc["epochs"] if x <= y)] for y in yrs], index=yrs)
    for setname, ix in (("epoch_years_n4", lc["epochs"]), ("annual_step_1989_2025", list(yrs))):
        for c in zc["classes"]:
            for tname in shares.columns:
                a_, b_ = step.loc[ix, c].values, shares.loc[ix, tname].values
                for meth, fn in (("spearman", stats.spearmanr), ("pearson", stats.pearsonr)):
                    r_, p_ = fn(a_, b_)
                    corr.append(dict(analysis=f"temporal_{setname}", year=np.nan, cell_m=np.nan, n=len(ix),
                                     lulc_class=c, target=tname, method=meth, r=r_, p=p_, for_inference=False))

    comp = pd.DataFrame(comp)
    corr = pd.DataFrame(corr)
    comp.to_csv(tab / "T_zone_composition.csv", index=False)
    corr.to_csv(tab / "T_zone_correlation.csv", index=False)
    pd.set_option("display.width", 220)
    print(comp.pivot_table(index=["year", "zone_name"], columns="lulc_class", values="pct_of_zone", sort=False)
          .round(1).to_string())
    print(corr[corr.analysis == "spatial"].pivot_table(index=["cell_m", "lulc_class", "target"], columns="year",
                                                        values="r").round(2).to_string())
    print(corr[(corr.analysis != "spatial") & (corr.method == "spearman") &
               corr.target.isin(["hot_zone_share", "cool_zone_share"])]
          [["analysis", "lulc_class", "target", "n", "r", "p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
