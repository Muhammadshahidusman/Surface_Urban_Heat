"""
09_pixel_trends.py | Riyadh SUHI | Phase 4, task 4.4 (D-24, D-25, D-35)

Per-pixel original Mann-Kendall test and Sen's slope of annual summer Landsat LST (LST_ged, 30 m).

Valid pixel-year: finite LST and n_valid >= lst.min_valid_obs_per_pixel (D-24).
Years: lst.years without lst.exclude_from_per_pixel (2003, 2010; D-24).
A pixel is tested only if it is valid in >= pixel_trend.min_year_fraction of the variant's years.

Variants (pixel_trend.variants)
  relative                    LST minus the AOI mean of valid pixels in the same summer (D-25 lead):
                              removes sensor offsets, scene timing and the regional summer signal
  absolute                    LST as retrieved
  absolute_harmonised         trend.l5_harmonise_offset_C subtracted in trend.l5_harmonise_years
  *_no_l7                     the same without the Landsat 7 years (lst.sensor_by_period.L7)

Statistics: S over all valid year pairs, Var(S) = n(n-1)(2n+5)/18 (continuous LST; ties ignored),
z with continuity correction, two-sided p; Sen's slope = median of pairwise slopes on actual years.

Outputs (paths.maps / pixel_trend.out_name), float32, nodata NaN, bands:
  1 sen_slope_C_per_decade, 2 mk_z, 3 mk_p, 4 n_years,
  5 sig (+1 / -1 where |z| > 1.96, else 0), 6 sig_fdr (+1 / -1 where Benjamini-Hochberg q <= fdr_q)
Table outputs/tables/T4_pixel_trends_summary.csv: slope statistics by land-cover history stratum.
Run:  python src/python/09_pixel_trends.py [--root DIR] [--variants relative ...]
Needs numpy, pandas, scipy, rasterio, pyyaml.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}
BANDS = ["sen_slope_C_per_decade", "mk_z", "mk_p", "n_years", "sig", "sig_fdr"]


def sen_mk(Y, x):
    """Y (m, T) float32 with NaN for invalid; x (T,) years. Returns slope/yr, S, n."""
    i, j = np.triu_indices(len(x), k=1)
    D = Y[:, j] - Y[:, i]
    S = np.nansum(np.sign(D), axis=1)
    sl = np.sort(D / (x[j] - x[i]).astype(np.float32), axis=1)      # NaN sorted to the end
    cnt = np.isfinite(sl).sum(axis=1)
    r = np.arange(len(sl))
    lo, hi = np.maximum((cnt - 1) // 2, 0), np.maximum(cnt // 2, 0)
    med = 0.5 * (sl[r, lo] + sl[r, hi])
    med[cnt == 0] = np.nan
    return med, S, np.isfinite(Y).sum(axis=1)


def bh(p, q):
    """Benjamini-Hochberg: True where rejected."""
    o = np.argsort(p)
    m = p.size
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej


def main():
    ls, tr, pt, lc = CFG["lst"], CFG["trend"], CFG["pixel_trend"], CFG["lulc"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--variants", nargs="*", default=pt["variants"])
    a = ap.parse_args()
    root = Path(a.root)
    y0, y1 = ls["years"]
    years = [y for y in range(y0, y1 + 1) if y not in ls["exclude_from_per_pixel"]]

    # stack of AOI pixels
    t0 = time.time()
    with rasterio.open(root / ls["landsat_dir"] / f"lst_summer_{years[0]}.tif") as r:
        prof, shape, tr30 = r.profile, r.shape, r.transform
    aoi = np.zeros(shape, bool)
    raw = {}
    for y in years:
        with rasterio.open(root / ls["landsat_dir"] / f"lst_summer_{y}.tif") as r:
            assert r.transform == tr30, f"{y}: grid differs"
            lst, nv = r.read(1), r.read(4)
        aoi |= np.isfinite(lst)
        raw[y] = np.where(np.isfinite(lst) & (nv >= ls["min_valid_obs_per_pixel"]), lst, np.nan).astype(np.float32)
    idx = np.nonzero(aoi.ravel())[0]
    Y = np.stack([raw.pop(y).ravel()[idx] for y in years], axis=1)          # (n_aoi, T)
    x = np.array(years, float)
    aoi_mean = np.nanmean(Y, axis=0, dtype=np.float64).astype(np.float32)   # float64 accumulation: float32 over 6.8 M rows drifts
    za = root / CFG["paths"]["tables"] / "T_zone_areas.csv"
    if za.exists():   # same AOI means, computed in float64 by 06_thermal_zones.py
        ref_mean = pd.read_csv(za).drop_duplicates("year").set_index("year").loc[years, "lst_mean_C"].values
        dev = np.abs(aoi_mean - ref_mean).max()
        assert dev < 0.01, f"AOI mean differs from T_zone_areas.csv by {dev:.3f} C"
        print(f"AOI means match T_zone_areas.csv (max difference {dev:.4f} C)")
    print(f"stack {Y.shape} read in {time.time() - t0:.0f} s")

    # land-cover history strata
    bu_code = {v: int(k) for k, v in lc["classes"].items()}
    maps = {}
    for e in lc["epochs"]:
        with rasterio.open(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[e]}_{e}")) as r:
            maps[e] = r.read(1).ravel()[idx]
    with rasterio.open(root / CFG["suhi"]["reference_zone_map"]) as r:
        ref = r.read(1).ravel()[idx] == 1
    B, BAR, VEG = bu_code["built_up"], bu_code["barren"], bu_code["vegetation"]
    e1, e2, e3, e4 = lc["epochs"]
    bu = {e: maps[e] == B for e in lc["epochs"]}
    strata = {
        "aoi_all": np.ones(idx.size, bool),
        "reference_zone": ref,
        "builtup_by_1989": bu[e1] & bu[e2] & bu[e3] & bu[e4],
        "builtup_new_1989_2001": ~bu[e1] & bu[e2] & bu[e3] & bu[e4],
        "builtup_new_2001_2013": ~bu[e1] & ~bu[e2] & bu[e3] & bu[e4],
        "builtup_new_2013_2025": ~bu[e1] & ~bu[e2] & ~bu[e3] & bu[e4],
        "barren_stable_outside_reference": np.logical_and.reduce([maps[e] == BAR for e in lc["epochs"]]) & ~ref,
        "vegetation_2025": maps[e4] == VEG,
    }

    l7 = ls["sensor_by_period"]["L7"]
    h0, h1 = tr["l5_harmonise_years"]
    unit = tr["slope_unit_years"]
    out_dir = root / CFG["paths"]["maps"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in a.variants:
        t0 = time.time()
        keep = np.ones(len(years), bool)
        if v.endswith("_no_l7"):
            keep = ~((x >= l7[0]) & (x <= l7[1]))
        xv = x[keep]
        base = v.replace("_no_l7", "")
        if base == "relative":
            off = aoi_mean[keep]
        elif base == "absolute_harmonised":
            off = np.where((xv >= h0) & (xv <= h1), tr["l5_harmonise_offset_C"], 0.0).astype(np.float32)
        elif base == "absolute":
            off = np.zeros(keep.sum(), np.float32)
        else:
            raise ValueError(v)
        min_n = int(np.ceil(pt["min_year_fraction"] * keep.sum()))
        n_pix = idx.size
        slope = np.full(n_pix, np.nan, np.float32)
        z = np.full(n_pix, np.nan, np.float32)
        n = np.zeros(n_pix, np.int16)
        for s0 in range(0, n_pix, pt["chunk_px"]):
            Yc = Y[s0:s0 + pt["chunk_px"]][:, keep] - off
            m_, S, nn = sen_mk(Yc, xv)
            var = nn * (nn - 1) * (2 * nn + 5) / 18.0
            with np.errstate(invalid="ignore", divide="ignore"):
                zz = np.where(S > 0, S - 1, np.where(S < 0, S + 1, 0)) / np.sqrt(var)
            slope[s0:s0 + len(Yc)], z[s0:s0 + len(Yc)], n[s0:s0 + len(Yc)] = m_ * unit, zz, nn
        tested = n >= min_n
        slope[~tested], z[~tested] = np.nan, np.nan
        p = np.full(n_pix, np.nan, np.float32)
        p[tested] = 2 * stats.norm.sf(np.abs(z[tested]))
        crit = stats.norm.ppf(1 - tr["alpha"] / 2)
        sig = np.where(tested, np.sign(slope) * (np.abs(z) > crit), np.nan).astype(np.float32)
        rej = np.zeros(n_pix, bool)
        rej[np.nonzero(tested)[0]] = bh(p[tested].astype(np.float64), pt["fdr_q"])
        sig_fdr = np.where(tested, np.sign(slope) * rej, np.nan).astype(np.float32)

        # write raster
        prof_o = dict(prof, count=len(BANDS), dtype="float32", nodata=np.nan, compress="lzw",
                      predictor=3, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        f = out_dir / pt["out_name"].format(variant=v)
        with rasterio.open(f, "w", **prof_o) as w:
            for b, (nm, arr) in enumerate(zip(BANDS, (slope, z, p, n.astype(np.float32), sig, sig_fdr)), 1):
                full = np.full(shape[0] * shape[1], np.nan, np.float32)
                full[idx] = arr
                if nm == "n_years":
                    full[idx[~tested]] = n[~tested]
                w.write(full.reshape(shape), b)
                w.set_band_description(b, nm)
            w.update_tags(variant=v, years=" ".join(str(int(y)) for y in xv), min_years=str(min_n),
                          script="src/python/09_pixel_trends.py", decision="D-35")

        for st, msk in strata.items():
            m = msk & tested
            s = slope[m]
            rows.append(dict(variant=v, stratum=st, years_in_variant=int(keep.sum()), min_years=min_n,
                             px_in_stratum=int(msk.sum()), px_tested=int(m.sum()),
                             km2_tested=m.sum() * 900 / 1e6,
                             slope_median=np.median(s) if s.size else np.nan,
                             slope_p25=np.percentile(s, 25) if s.size else np.nan,
                             slope_p75=np.percentile(s, 75) if s.size else np.nan,
                             slope_mean=s.mean() if s.size else np.nan,
                             pct_sig_pos=100 * (sig[m] > 0).mean() if s.size else np.nan,
                             pct_sig_neg=100 * (sig[m] < 0).mean() if s.size else np.nan,
                             pct_fdr_pos=100 * (sig_fdr[m] > 0).mean() if s.size else np.nan,
                             pct_fdr_neg=100 * (sig_fdr[m] < 0).mean() if s.size else np.nan))
        print(f"{v}: {tested.sum():,} of {n_pix:,} px tested (>= {min_n} of {keep.sum()} years), "
              f"median slope {np.nanmedian(slope):+.3f} C/decade, {time.time() - t0:.0f} s -> {f.name}")

    t = pd.DataFrame(rows)
    tab = root / CFG["paths"]["tables"]
    fo = tab / "T4_pixel_trends_summary.csv"
    if fo.exists() and set(a.variants) != set(pt["variants"]):
        old = pd.read_csv(fo)
        t = pd.concat([old[~old.variant.isin(a.variants)], t], ignore_index=True)
    t.to_csv(fo, index=False)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
