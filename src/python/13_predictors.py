"""
13_predictors.py | Riyadh SUHI | Phase 5, task 5.1 (D-13 item 9, D-30, D-32, D-38, D-39)

Predictor tables for the attribution models, one row per grid cell, complete cases only.

Grids
  landsat90  90 m cells built from 3 x 3 blocks of the 30 m Landsat grid (as 05b / 10_hotspots); target =
             mean summer LST_ged of the epoch year over valid 30 m pixels (n_valid >= 2, D-24)
  modis1km   the MODIS 1 km cells (attribution.modis_epochs: 2013, 2025); targets = MODIS day and night LST
             of the epoch summer; 30 m predictors averaged into each cell by pixel-centre binning

Predictors (attribution.predictors; building height dropped, D-38)
  frac_built, frac_veg, frac_barren, frac_water  share of classified 30 m pixels, corrected map (D-30)
  NDVI, NDBI, BSI, MNDWI, albedo                 mean of 30 m values from the predictor composite with
                                                 saturated views masked (D-39); albedo after Liang (2001)
  elevation                                      Copernicus DEM GLO-30, reprojected to the 30 m grid (bilinear)
  dist_major_road                                m from the cell centre to the nearest OSM major road (2025
                                                 snapshot for every epoch: D-13, Limitations)
  dist_city_centre                               m from the cell centre to attribution.city_centre_lonlat
Also stored: cell x, y (EPSG:32638 centre), block ids for attribution.cv_block_m and cv_block_sensitivity_m,
n of valid 30 m pixels, share of 30 m pixels with no unsaturated view (sat_excluded_share).

A cell enters the table when every predictor and the target are present; the counts dropped per
reason are printed and written to T5_predictor_cells.csv.

Outputs: attribution.predictor_out (parquet), outputs/tables/T5_predictor_cells.csv
Run:  python src/python/13_predictors.py [--root DIR] [--epochs 2013 ...]
Needs numpy, pandas, pyarrow, rasterio, geopandas, shapely, pyyaml.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}
SPECTRAL = ["NDVI", "NDBI", "BSI", "MNDWI", "albedo"]
FRACS = {"frac_built": "built_up", "frac_veg": "vegetation", "frac_barren": "barren", "frac_water": "water"}


def block_sum(a, agg):
    h, w = (a.shape[0] // agg) * agg, (a.shape[1] // agg) * agg
    return a[:h, :w].reshape(h // agg, agg, w // agg, agg).sum(axis=(1, 3))


def bin_sum(a, idx, n):
    return np.bincount(idx, weights=a, minlength=n)


def nearest_dist(x, y, lines):
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=lines.crs)
    j = gpd.sjoin_nearest(pts, lines[["geometry"]], distance_col="d")
    return j.groupby(level=0)["d"].first().reindex(pts.index).values


def main():
    at, ls, lc = CFG["attribution"], CFG["lst"], CFG["lulc"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--epochs", type=int, nargs="*", default=lc["epochs"])
    a = ap.parse_args()
    root = Path(a.root)
    crs = CFG["crs"]["working"]
    res30 = CFG["landsat"]["scale_m"]
    agg = at["grid_landsat_m"] // res30
    codes = {v: int(k) for k, v in lc["classes"].items()}
    al = at["albedo_liang2001"]

    with rasterio.open(root / lc["analysis_map"].format(tag="E4_2025")) as r:
        shape, tr30, crs30 = r.shape, r.transform, r.crs

    # static layers on the 30 m grid
    tiles = sorted((root / at["dem_dir"]).glob("*.tif"))
    srcs = [rasterio.open(t) for t in tiles]
    mos, mtr = merge(srcs)
    dem = np.full(shape, np.nan, np.float32)
    reproject(mos[0], dem, src_transform=mtr, src_crs=srcs[0].crs, dst_transform=tr30, dst_crs=crs30,
              resampling=Resampling.bilinear, src_nodata=srcs[0].nodata, dst_nodata=np.nan)
    for s_ in srcs:
        s_.close()
    roads = gpd.read_file(root / at["osm_file"]).to_crs(crs)
    cx, cy = gpd.GeoSeries([Point(*at["city_centre_lonlat"])], crs=4326).to_crs(crs).iloc[0].coords[0]
    print(f"DEM tiles {len(tiles)}, roads {len(roads)}, centre {cx:.0f} E {cy:.0f} N")

    blocks = {f"block_{b // 1000}km": b for b in (at["cv_block_m"], at["cv_block_sensitivity_m"])}
    cell_rows = []
    out_t = root / CFG["paths"]["tables"]

    for e in a.epochs:
        tag = f"{EPOCH_ID[e]}_{e}"
        with rasterio.open(root / lc["analysis_map"].format(tag=tag)) as r:
            lu = r.read(1)
        with rasterio.open(root / ls["landsat_dir"] / f"lst_summer_{e}.tif") as r:
            lst, nv = r.read(1).astype(np.float64), r.read(4)
            assert r.transform == tr30
        with rasterio.open(root / at["predictor_composite"].format(tag=tag)) as r:
            assert r.transform == tr30, "predictor composite grid differs from the LULC grid"
            d = dict(zip(r.descriptions, range(1, r.count + 1)))
            sp = {k: r.read(d[k]).astype(np.float64) for k in ("NDVI", "NDBI", "BSI", "MNDWI")}
            bands = {k: r.read(d[k]).astype(np.float64) for k in ("blue", "red", "nir", "swir1", "swir2")}
            n_unsat = r.read(d["n_obs_unsat"])
        sp["albedo"] = sum(al[k] * bands[k] for k in bands) + al["const"]
        inside = lu > 0
        sp_ok = inside & (n_unsat > 0) & np.isfinite(sp["albedo"])
        sp_ok &= np.logical_and.reduce([bands[k] <= at["max_valid_reflectance"] for k in bands])   # D-39 guard
        lst_ok = inside & np.isfinite(lst) & (nv >= ls["min_valid_obs_per_pixel"])
        dem_ok = inside & np.isfinite(dem)

        grids = [("landsat90", None)] + ([("modis1km", m) for m in ("modis",)] if e in at["modis_epochs"] else [])
        for grid, _ in grids:
            if grid == "landsat90":
                n_in = block_sum(inside.astype(float), agg)
                S = lambda v, ok: block_sum(np.where(ok, v, 0.0), agg)          # noqa: E731
                C = lambda ok: block_sum(ok.astype(float), agg)                   # noqa: E731
                rows_, cols_ = np.indices(n_in.shape)
                xs = tr30.c + (cols_ + 0.5) * agg * res30
                ys = tr30.f - (rows_ + 0.5) * agg * res30
                need = at["min_valid_30m_of_9"]
                tgt = {"lst_C": (S(lst, lst_ok), C(lst_ok))}
                keep_in = n_in >= need
            else:
                with rasterio.open(root / CFG["modis"]["dir"] / f"modis_day_{e}.tif") as r:
                    day, tr1k, sh1k = r.read(1).astype(np.float64), r.transform, r.shape
                with rasterio.open(root / CFG["modis"]["dir"] / f"modis_night_{e}.tif") as r:
                    night = r.read(1).astype(np.float64)
                xc = tr30.c + (np.arange(shape[1]) + 0.5) * tr30.a
                yc = tr30.f + (np.arange(shape[0]) + 0.5) * tr30.e
                mc = np.floor((xc - tr1k.c) / tr1k.a).astype(int)
                mr = np.floor((yc - tr1k.f) / tr1k.e).astype(int)
                okc, okr = (mc >= 0) & (mc < sh1k[1]), (mr >= 0) & (mr < sh1k[0])
                idx = (mr[:, None] * sh1k[1] + mc[None, :])
                inb = (okr[:, None] & okc[None, :]).ravel()
                ii = idx.ravel()[inb]
                ncell = sh1k[0] * sh1k[1]
                S = lambda v, ok: bin_sum(np.where(ok, v, 0.0).ravel()[inb], ii, ncell).reshape(sh1k)   # noqa: E731
                C = lambda ok: bin_sum(ok.astype(float).ravel()[inb], ii, ncell).reshape(sh1k)          # noqa: E731
                n_in = C(inside)
                nominal = (tr1k.a / res30) ** 2
                need = at["min_valid_share_1km"] * nominal
                rows_, cols_ = np.indices(sh1k)
                xs = tr1k.c + (cols_ + 0.5) * tr1k.a
                ys = tr1k.f + (rows_ + 0.5) * tr1k.e
                tgt = {"modis_day_C": (np.where(np.isfinite(day) & (day != 0), day, np.nan), None),
                       "modis_night_C": (np.where(np.isfinite(night) & (night != 0), night, np.nan), None)}
                keep_in = n_in >= need

            df = {"x": xs.ravel(), "y": ys.ravel(), "n_inside_30m": n_in.ravel()}
            for k, (sv, cv) in tgt.items():
                df[k] = (sv / np.where(cv >= need, cv, np.nan)).ravel() if cv is not None else sv.ravel()
            n_lu = C(inside)
            for k, cls in FRACS.items():
                df[k] = (C(lu == codes[cls]) / np.where(n_lu > 0, n_lu, np.nan)).ravel()
            n_sp = C(sp_ok)
            for k in SPECTRAL:
                df[k] = (S(sp[k], sp_ok) / np.where(n_sp >= need, n_sp, np.nan)).ravel()
            n_dem = C(dem_ok)
            df["elevation"] = (S(dem.astype(np.float64), dem_ok) / np.where(n_dem >= need, n_dem, np.nan)).ravel()
            df["sat_excluded_share"] = (C(inside & (n_unsat == 0)) / np.where(n_lu > 0, n_lu, np.nan)).ravel()
            df = pd.DataFrame(df)
            df = df[keep_in.ravel()].copy()

            targets = list(tgt)
            preds_no_dist = list(FRACS) + SPECTRAL + ["elevation"]
            n0 = len(df)
            miss = {f"missing_{c}": int(df[c].isna().sum()) for c in targets + preds_no_dist}
            df = df.dropna(subset=targets + preds_no_dist)
            df["dist_major_road"] = nearest_dist(df.x.values, df.y.values, roads)
            df["dist_city_centre"] = np.hypot(df.x - cx, df.y - cy)
            for nm, b in blocks.items():
                df[nm] = ((df.x - tr30.c) // b).astype(int).astype(str) + "_" + ((tr30.f - df.y) // b).astype(int).astype(str)
            df.insert(0, "epoch", e)
            fo = root / at["predictor_out"].format(grid=grid, epoch=e)
            fo.parent.mkdir(parents=True, exist_ok=True)
            df.reset_index(drop=True).to_parquet(fo, index=False)
            row = dict(epoch=e, grid=grid, cells_inside=n0, cells_complete=len(df),
                       pct_complete=100 * len(df) / n0, **miss,
                       n_blocks_5km=df["block_5km"].nunique(), n_blocks_10km=df["block_10km"].nunique())
            cell_rows.append(row)
            print(f"{e} {grid}: {len(df):,} of {n0:,} cells complete ({row['pct_complete']:.1f}%); "
                  f"blocks 5 km {row['n_blocks_5km']}, 10 km {row['n_blocks_10km']} -> {fo.name}")

    t = pd.DataFrame(cell_rows)
    fo = out_t / "T5_predictor_cells.csv"
    if fo.exists() and set(a.epochs) != set(lc["epochs"]):
        old = pd.read_csv(fo)
        t = pd.concat([old[~old.epoch.isin(a.epochs)], t], ignore_index=True)
    t.to_csv(fo, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
