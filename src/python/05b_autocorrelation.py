"""
05b_autocorrelation.py | Riyadh SUHI | Phase 4 settings (D-32): Gi* distance band and CV block size

Spatial autocorrelation of summer Landsat LST (band LST_ged) for the four LULC epoch years, on the
hotspot analysis grid (hotspot.analysis_scale_m, 90 m: mean of 3 x 3 valid 30 m pixels, at least 5 of 9,
30 m pixels with n_valid < lst.min_valid_obs_per_pixel masked), inside the AOI.

Exact statistics over ALL cell pairs, computed with FFT convolutions of disk kernels (no sampling):
  - empirical semivariogram in distance annuli up to autocorr.max_lag_m
  - global Moran's I for cumulative fixed distance bands (binary weights), z-score under normality
    (Cliff and Ord 1981), as in incremental spatial autocorrelation
Model: nested exponential semivariogram, nugget + local structure + regional structure
  gamma(h) = c0 + c1 (1 - exp(-3h/a1)) + c2 (1 - exp(-3h/a2))
  a1 = local practical range (neighbourhood-scale LST pattern); a2 = regional city-desert gradient
  (non-stationary: a2 exceeds the 20 km lag limit). The Moran's I z-score of cumulative bands rises
  monotonically (no peak), as expected with a regional gradient and 0.76 M cells.
Settings (D-32, set in config, checked here):
  - hotspot.distance_band_m  = local range a1 (1.75-2.17 km in 1989-2025) -> 2,000 m
  - attribution.cv_block_m   = provisional, >= 2 x a1 -> 5,000 m; confirmed in Phase 5 from the
                               model-residual semivariogram, with attribution.cv_block_sensitivity_m
Inputs:  data/interim/LST_Landsat/lst_summer_<YEAR>.tif, paths.boundary_shp
Outputs: outputs/tables/T_autocorr_variogram.csv, T_autocorr_moran.csv, T_autocorr_summary.csv
Run:  python src/python/05b_autocorrelation.py [--root DIR]
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import geometry_mask
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))


def load_90m(root, year, inside30, agg, min_valid, min_obs):
    with rasterio.open(root / CFG["paths"]["interim"] / "LST_Landsat" / f"lst_summer_{year}.tif") as r:
        lst = r.read(1).astype(np.float64)
        nv = r.read(4)
    ok = inside30 & np.isfinite(lst) & (nv >= min_obs)
    lst[~ok] = 0.0
    h, w = (lst.shape[0] // agg) * agg, (lst.shape[1] // agg) * agg
    s = lst[:h, :w].reshape(h // agg, agg, w // agg, agg).sum(axis=(1, 3))
    c = ok[:h, :w].reshape(h // agg, agg, w // agg, agg).sum(axis=(1, 3))
    m = c >= min_valid
    x = np.where(m, s / np.maximum(c, 1), 0.0)
    return x, m


def disk(rad_cells):
    r = int(np.floor(rad_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy ** 2 + xx ** 2 <= rad_cells ** 2).astype(np.float64)


def nested(h, c0, c1, a1, c2, a2):
    return c0 + c1 * (1 - np.exp(-3 * h / a1)) + c2 * (1 - np.exp(-3 * h / a2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    ac = CFG["autocorr"]
    res30 = CFG["landsat"]["scale_m"]
    res = CFG["hotspot"]["analysis_scale_m"]
    agg = res // res30
    with rasterio.open(root / CFG["lulc"]["frozen_map"].format(tag="E4_2025")) as r:
        shape, tr = r.shape, r.transform
    aoi = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
    inside30 = geometry_mask(aoi.geometry, out_shape=shape, transform=tr, invert=True)

    edges = sorted(set(list(range(res, ac["fine_until_m"] + 1, res)) +
                       list(range(ac["fine_until_m"], ac["max_lag_m"] + 1, ac["coarse_step_m"]))))
    vrows, mrows, srows = [], [], []
    for year in ac["years"]:
        x, m = load_90m(root, year, inside30, agg, ac["min_valid_30m_of_9"], CFG["lst"]["min_valid_obs_per_pixel"])
        mf = m.astype(np.float64)
        n = mf.sum()
        z = np.where(m, x - x[m].mean(), 0.0)
        s0 = (z ** 2).sum()
        prev_m = prev_z = None
        for d in edges:
            k = disk(d / res)
            dm = np.rint(fftconvolve(mf, k, mode="same")) * mf      # neighbour counts incl. self
            dz = fftconvolve(z, k, mode="same") * mf
            # Moran's I, cumulative band 0-d, binary symmetric weights, self excluded
            kcount = dm - mf
            W = kcount.sum()
            num = (z * dz).sum() - s0
            I = (n / W) * num / s0
            S1, S2 = 2 * W, (4 * kcount ** 2).sum()
            EI = -1 / (n - 1)
            VI = (n ** 2 * S1 - n * S2 + 3 * W ** 2) / ((n ** 2 - 1) * W ** 2) - EI ** 2
            mrows.append(dict(year=year, band_m=d, moran_I=I, z=(I - EI) / np.sqrt(VI), mean_neighbours=W / n))
            # semivariogram for the annulus (previous edge, d]
            if prev_m is not None:
                am, az = dm - prev_m, dz - prev_z
                pairs = (mf * am).sum()
                gamma = ((z ** 2 * am).sum() - (z * az).sum()) / pairs
                vrows.append(dict(year=year, lag_lo_m=prev_d, lag_hi_m=d, lag_mid_m=(prev_d + d) / 2,
                                  gamma=gamma, pairs=pairs))
            prev_m, prev_z, prev_d = dm, dz, d
        vy = pd.DataFrame([v for v in vrows if v["year"] == year])
        p, _ = curve_fit(nested, vy.lag_mid_m, vy.gamma, p0=[0.3, 1.0, 800, 2.0, 15000],
                         bounds=([0, 0, res, 0, 2000], [np.inf, np.inf, 5000, np.inf, 200000]), maxfev=50000)
        rmse = float(np.sqrt(np.mean((nested(vy.lag_mid_m, *p) - vy.gamma) ** 2)))
        my = pd.DataFrame([v for v in mrows if v["year"] == year]).reset_index(drop=True)
        zz = my.z.values
        srows.append(dict(year=year, cells=int(n), variance=float(s0 / n), nugget=p[0], c_local=p[1],
                          range_local_m=p[2], c_regional=p[3], range_regional_m=p[4], fit_rmse=rmse,
                          moran_z_monotonic=bool(np.all(np.diff(zz) > 0))))
        print(year, srows[-1])

    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(vrows).to_csv(out / "T_autocorr_variogram.csv", index=False)
    pd.DataFrame(mrows).to_csv(out / "T_autocorr_moran.csv", index=False)
    s = pd.DataFrame(srows)
    s["gi_band_m_config"] = CFG["hotspot"]["distance_band_m"]
    s["cv_block_m_config"] = CFG["attribution"]["cv_block_m"]
    s["cv_block_ge_2x_local_range"] = s.cv_block_m_config >= 2 * s.range_local_m
    s.to_csv(out / "T_autocorr_summary.csv", index=False)
    pd.set_option("display.width", 170)
    print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
