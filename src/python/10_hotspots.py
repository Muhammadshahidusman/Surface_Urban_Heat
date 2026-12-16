"""
10_hotspots.py | Riyadh SUHI | Phase 4, task 4.5 (D-13 item 6, D-24, D-32, D-36)

Getis-Ord Gi* hot and cold spots of summer LST per epoch, and hot-spot frequency (persistence).

Data: LST_ged of the epoch summer, 30 m averaged to 90 m (hotspot.analysis_scale_m); a 90 m cell needs
autocorr.min_valid_30m_of_9 valid 30 m pixels (n_valid >= 2, D-24) inside the AOI (same loader as
05b_autocorrelation.py, which set the band).
Weights: fixed distance band hotspot.distance_band_m (2,000 m, D-32), binary, self included (Gi*).
Row standardisation (hotspot.row_standardize) multiplies each cell's weights by a constant, which leaves
the Gi* z-score unchanged, so the z-scores below hold for both.
  z_i = (sum_j w_ij x_j - xbar W_i) / (S sqrt((n W_i - W_i^2) / (n - 1))),  W_i = sum_j w_ij
  xbar, S = mean and population standard deviation over all n valid cells (Ord and Getis 1995).
Edge cells use only their valid neighbours (W_i smaller). Computed exactly by FFT convolution.
Hot spot: z > hotspot.z_threshold; cold spot: z < -z_threshold (locked 1.96, D-13).

Domains (hotspot.domains, D-36): aoi = whole AOI (locked run); urban = main urban core of the 2025
corrected map: 90 m cells whose built-up density in a 1 km window is >= 50 %, largest contiguous patch,
holes filled, clipped to the AOI; the same domain for every epoch (map hotspot_urban_domain.tif).
xbar and S are taken over the valid cells of the domain. Urban outputs carry the suffix _urban.

Outputs (paths.maps):
  gi_<YEAR>.tif                bands gi_z, class (+1 hot, -1 cold, 0 not significant); NaN outside
  hotspot_frequency.tif        bands hot_count, cold_count, n_epochs (of hotspot.epochs)
  hotspot_frequency_annual.tif bands hot_count, cold_count, n_years (every summer except 2003, 2010)
Tables (paths.tables):
  T4_hotspots.csv              per epoch: hot / cold / not-significant area and mean LULC fractions
  T4_hotspot_frequency.csv     area by hot / cold count, epochs and annual
Run:  python src/python/10_hotspots.py [--root DIR]
Needs numpy, pandas, scipy, rasterio, geopandas, pyyaml.
"""
import argparse
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import geometry_mask
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("ac05b", HERE / "05b_autocorrelation.py")
AC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AC)
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def gi_star(x, m, k):
    mf = m.astype(np.float64)
    n = mf.sum()
    xv = np.where(m, x, 0.0)
    xbar = xv[m].mean()
    S = np.sqrt((xv[m] ** 2).mean() - xbar ** 2)
    W = np.rint(fftconvolve(mf, k, mode="same"))
    sw = fftconvolve(xv, k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (sw - xbar * W) / (S * np.sqrt((n * W - W ** 2) / (n - 1)))
    z[~m] = np.nan
    return z


def write(path, prof, bands, names):
    with rasterio.open(path, "w", **dict(prof, count=len(bands))) as w:
        for b, (arr, nm) in enumerate(zip(bands, names), 1):
            w.write(arr.astype(np.float32), b)
            w.set_band_description(b, nm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    hs, ls, lc = CFG["hotspot"], CFG["lst"], CFG["lulc"]
    res30, res = CFG["landsat"]["scale_m"], hs["analysis_scale_m"]
    agg = res // res30
    zt = hs["z_threshold"]
    min_valid, min_obs = CFG["autocorr"]["min_valid_30m_of_9"], ls["min_valid_obs_per_pixel"]

    with rasterio.open(root / lc["analysis_map"].format(tag="E4_2025")) as r:
        shape, tr30, prof30 = r.shape, r.transform, r.profile
    aoi = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
    inside30 = geometry_mask(aoi.geometry, out_shape=shape, transform=tr30, invert=True)
    h, w = (shape[0] // agg) * agg, (shape[1] // agg) * agg
    tr90 = tr30 * tr30.scale(agg, agg)
    prof = dict(prof30, height=h // agg, width=w // agg, transform=tr90, dtype="float32", nodata=np.nan,
                compress="lzw", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    k = AC.disk(hs["distance_band_m"] / res)
    km2 = res ** 2 / 1e6
    out_m, out_t = root / CFG["paths"]["maps"], root / CFG["paths"]["tables"]
    out_m.mkdir(parents=True, exist_ok=True)

    def frac90(mask30):
        mf = mask30[:h, :w].astype(np.float64)
        return mf.reshape(h // agg, agg, w // agg, agg).mean(axis=(1, 3))

    codes = {v: int(kk) for kk, v in lc["classes"].items()}

    # domains (D-36): whole AOI, and a fixed urban domain for all epochs
    doms = {}
    for d in hs["domains"]:
        if d == "aoi":
            doms[d] = np.ones((h // agg, w // agg), bool)
        elif d == "urban":
            e = hs["urban_domain_epoch"]
            with rasterio.open(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[e]}_{e}")) as r:
                bu = r.read(1) == codes["built_up"]
            win = int(round(hs["urban_core_window_m"] / res)) | 1          # odd window, 11 cells at 90 m
            dens = fftconvolve(frac90(bu), np.ones((win, win)) / win ** 2, mode="same")
            lab, _ = ndi.label(dens >= hs["urban_core_min_builtup"])
            main = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
            doms[d] = ndi.binary_fill_holes(main) & (frac90(inside30) >= 0.5)
            write(out_m / "hotspot_urban_domain.tif", prof, [np.where(frac90(inside30) > 0, doms[d], np.nan)],
                  ["urban_core_domain"])
        else:
            raise ValueError(d)
    sfx = {d: "" if d == "aoi" else f"_{d}" for d in doms}
    inside90 = frac90(inside30) >= 0.5
    for d, dm in doms.items():
        print(f"domain {d}: {(dm & inside90).sum() * km2:,.1f} km2 inside the AOI")

    rows, freq_rows = [], []
    acc = {d: [None, None, None] for d in doms}
    for y in hs["epochs"]:
        x, m0 = AC.load_90m(root, y, inside30, agg, min_valid, min_obs)
        with rasterio.open(root / lc["analysis_map"].format(tag=f"{EPOCH_ID[y]}_{y}")) as r:
            lu = r.read(1)
        fr = {c: frac90(lu == codes[c]) for c in codes}
        for d, dm in doms.items():
            m = m0 & dm
            z = gi_star(x, m, k)
            cls = np.where(m, np.sign(z) * (np.abs(z) > zt), np.nan)
            write(out_m / f"gi{sfx[d]}_{y}.tif", prof, [z, cls], ["gi_z", "class"])
            hot, cold = m & (z > zt), m & (z < -zt)
            a_ = acc[d]
            a_[0] = hot.astype(int) if a_[0] is None else a_[0] + hot
            a_[1] = cold.astype(int) if a_[1] is None else a_[1] + cold
            a_[2] = m.astype(int) if a_[2] is None else a_[2] + m
            for lab, sel in (("hot", hot), ("cold", cold), ("not_significant", m & ~hot & ~cold), ("all_valid", m)):
                row = dict(domain=d, year=y, group=lab, cells=int(sel.sum()), km2=sel.sum() * km2,
                           pct_of_valid=100 * sel.sum() / m.sum(), lst_mean_C=x[sel].mean(),
                           gi_z_mean=np.nanmean(z[sel]))
                row.update({f"frac_{c}_mean": fr[c][sel].mean() for c in codes})
                rows.append(row)
            print(f"{d} {y}: hot {hot.sum() * km2:,.1f} km2 ({100 * hot.sum() / m.sum():.1f}%), "
                  f"cold {cold.sum() * km2:,.1f} km2 ({100 * cold.sum() / m.sum():.1f}%), built-up fraction hot "
                  f"{fr['built_up'][hot].mean():.2f} / cold {fr['built_up'][cold].mean():.2f}, "
                  f"z {np.nanmin(z):.1f} to {np.nanmax(z):.1f}")

    for d in doms:
        hot_e, cold_e, n_e = acc[d]
        va = n_e > 0
        write(out_m / f"hotspot_frequency{sfx[d]}.tif", prof,
              [np.where(va, hot_e, np.nan), np.where(va, cold_e, np.nan), np.where(va, n_e, np.nan)],
              ["hot_count", "cold_count", "n_epochs"])
        full = n_e == len(hs["epochs"])
        for kind, arr in (("hot", hot_e), ("cold", cold_e)):
            for c in range(len(hs["epochs"]) + 1):
                freq_rows.append(dict(domain=d, set="epochs", kind=kind, count=c, km2=(full & (arr == c)).sum() * km2,
                                      pct=100 * (full & (arr == c)).sum() / full.sum()))

    if hs["annual_frequency"]:
        years = [yy for yy in range(ls["years"][0], ls["years"][1] + 1) if yy not in ls["exclude_from_per_pixel"]]
        ann = {d: [np.zeros((h // agg, w // agg), int) for _ in range(3)] for d in doms}
        for yy in years:
            x, m0 = AC.load_90m(root, yy, inside30, agg, min_valid, min_obs)
            for d, dm in doms.items():
                m = m0 & dm
                z = gi_star(x, m, k)
                ann[d][0] += m & (z > zt)
                ann[d][1] += m & (z < -zt)
                ann[d][2] += m
        for d in doms:
            hot_a, cold_a, n_a = ann[d]
            va = n_a > 0
            write(out_m / f"hotspot_frequency_annual{sfx[d]}.tif", prof,
                  [np.where(va, hot_a, np.nan), np.where(va, cold_a, np.nan), np.where(va, n_a, np.nan)],
                  ["hot_count", "cold_count", "n_years"])
            # share of a cell's valid years in which it is a hot / cold spot
            sel = n_a >= int(np.ceil(CFG["pixel_trend"]["min_year_fraction"] * len(years)))
            for kind, arr in (("hot", hot_a), ("cold", cold_a)):
                share = np.where(sel, arr / np.maximum(n_a, 1), np.nan)
                bins = {"share 0": share == 0, "share >0-0.25": (share > 0) & (share <= 0.25),
                        "share >0.25-0.5": (share > 0.25) & (share <= 0.5),
                        "share >0.5-0.75": (share > 0.5) & (share <= 0.75),
                        "share >0.75-<1": (share > 0.75) & (share < 1), "share 1 (every year)": share == 1}
                for lab, bb in bins.items():
                    sl = sel & bb
                    freq_rows.append(dict(domain=d, set="annual", kind=kind, count=lab, km2=sl.sum() * km2,
                                          pct=100 * sl.sum() / sel.sum()))
            print(f"annual {d}: {len(years)} summers, cells with >= 80% valid years {sel.sum():,}")

    pd.DataFrame(rows).to_csv(out_t / "T4_hotspots.csv", index=False)
    f = pd.DataFrame(freq_rows)
    f.to_csv(out_t / "T4_hotspot_frequency.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f.round(2).to_string(index=False))

if __name__ == "__main__":
    main()
