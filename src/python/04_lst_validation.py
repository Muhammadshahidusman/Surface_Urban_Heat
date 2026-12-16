"""
04_lst_validation.py | Riyadh SUHI | Phase 3, task 3.3

Cross-check of Landsat summer LST (LST_ged, about 10:00-10:30 local) against MODIS Aqua day LST
(MYD11A2, about 13:30) for the overlap years 2003-2025.

The two products are measured at different times of day, so they are not expected to be equal.
The check asks whether they agree in pattern:
  1. spatial: Pearson r across 1 km cells within each summer, and RMSE after removing the mean offset
  2. temporal: correlation of the yearly AOI means and of their year-to-year anomalies
  3. stability of the offset (MODIS minus Landsat) across years and sensors

Method
  - Landsat 30 m pixels are averaged into the MODIS 1 km cells (both EPSG:32638).
  - Landsat pixels with n_valid < 2 are dropped (D-24).
  - A 1 km cell is kept only if at least 80 % of its 30 m pixels are valid.

Outputs
  outputs/tables/T_lst_validation.csv       one row per year
  outputs/qc/lst_landsat_modis_cells.csv    one row per 1 km cell and year
  printed summary (copy into the worklog)

Run from the project root:  python src/python/04_lst_validation.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LANDSAT_DIR = ROOT / "data/interim/LST_Landsat"
MODIS_DIR = ROOT / "data/interim/LST_MODIS"
OUT_TABLE = ROOT / "outputs/tables/T_lst_validation.csv"
OUT_CELLS = ROOT / "outputs/qc/lst_landsat_modis_cells.csv"

YEARS = range(2003, 2026)
MIN_VALID_OBS = 2          # D-24
MIN_CELL_COVER = 0.80      # share of valid 30 m pixels needed in a 1 km cell
MIN_CELLS = 500            # a year with fewer complete cells is reported but not compared
SENSOR = {y: ("L7" if y <= 2012 else "L8" if y <= 2021 else "L8+L9") for y in YEARS}


def read_geotiff(path):
    """Return (array with bands last, x0, y0, dx, dy) for a north-up GeoTIFF."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = page.tags
        scale = tags["ModelPixelScaleTag"].value
        tie = tags["ModelTiepointTag"].value
        arr = tif.asarray()
    if arr.ndim == 3 and arr.shape[0] <= 8 and arr.shape[-1] > 8:
        arr = np.moveaxis(arr, 0, -1)
    x0, y0 = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
    return arr.astype("float32"), x0, y0, scale[0], scale[1]


def landsat_to_modis(lst, nv, lx0, ly0, ldx, ldy, mx0, my0, mdx, mdy, mshape):
    """Average Landsat pixels into MODIS cells. Returns mean and valid-share grids."""
    rows, cols = lst.shape
    xc = lx0 + (np.arange(cols) + 0.5) * ldx
    yc = ly0 - (np.arange(rows) + 0.5) * ldy
    mc = np.floor((xc - mx0) / mdx).astype(int)
    mr = np.floor((my0 - yc) / mdy).astype(int)
    ok_c = (mc >= 0) & (mc < mshape[1])
    ok_r = (mr >= 0) & (mr < mshape[0])
    idx = (mr[:, None] * mshape[1] + mc[None, :])
    inside = ok_r[:, None] & ok_c[None, :]
    valid = inside & np.isfinite(lst) & (lst != 0) & (nv >= MIN_VALID_OBS)
    n_cells = mshape[0] * mshape[1]
    s = np.bincount(idx[valid], weights=lst[valid], minlength=n_cells)
    n = np.bincount(idx[valid], minlength=n_cells)
    n_all = np.bincount(idx[inside], minlength=n_cells)
    expected = (mdx / ldx) * (mdy / ldy)
    mean = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(mshape)
    share = (n / expected).reshape(mshape)
    share_inside = (n_all / expected).reshape(mshape)
    return mean, share, share_inside


def main():
    rows, cell_rows = [], []
    for y in YEARS:
        lpath, mpath = LANDSAT_DIR / f"lst_summer_{y}.tif", MODIS_DIR / f"modis_day_{y}.tif"
        if not lpath.exists() or not mpath.exists():
            print(f"{y}: missing file, skipped")
            continue
        la, lx0, ly0, ldx, ldy = read_geotiff(lpath)
        ma, mx0, my0, mdx, mdy = read_geotiff(mpath)
        lmean, share, share_in = landsat_to_modis(la[..., 0], la[..., 3], lx0, ly0, ldx, ldy,
                                                  mx0, my0, mdx, mdy, ma.shape[:2])
        mday = ma[..., 0]
        keep = (share >= MIN_CELL_COVER) & np.isfinite(lmean) & np.isfinite(mday) & (mday != 0)
        L, M = lmean[keep], mday[keep]
        if keep.sum() < MIN_CELLS:
            print(f"{y} {SENSOR[y]:6s} cells {keep.sum():5d}  too few complete 1 km cells, not compared")
            rows.append(dict(year=y, sensor=SENSOR[y], n_cells=int(keep.sum())))
            continue
        off = M - L
        r, _ = stats.pearsonr(L, M)
        slope, intercept = np.polyfit(L, M, 1)
        rows.append(dict(year=y, sensor=SENSOR[y], n_cells=int(keep.sum()),
                         landsat_mean_C=L.mean(), modis_day_mean_C=M.mean(),
                         offset_modis_minus_landsat_C=off.mean(), offset_sd_C=off.std(),
                         spatial_r=r, rmse_after_offset_C=np.sqrt(np.mean((off - off.mean()) ** 2)),
                         slope_modis_on_landsat=slope))
        rr, cc = np.nonzero(keep)
        cell_rows.append(pd.DataFrame(dict(year=y, row=rr, col=cc, landsat_C=L, modis_day_C=M,
                                           landsat_valid_share=share[keep])))
        print(f"{y} {SENSOR[y]:6s} cells {keep.sum():5d}  Landsat {L.mean():5.2f}  MODIS {M.mean():5.2f}  "
              f"offset {off.mean():+5.2f}  r {r:.2f}")

    t_all = pd.DataFrame(rows)
    t = t_all.dropna(subset=["spatial_r"]).reset_index(drop=True)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_CELLS.parent.mkdir(parents=True, exist_ok=True)
    t_all.round(4).to_csv(OUT_TABLE, index=False)
    pd.concat(cell_rows).round(3).to_csv(OUT_CELLS, index=False)

    # Temporal agreement of yearly AOI means
    r_t, p_t = stats.pearsonr(t.landsat_mean_C, t.modis_day_mean_C)
    da, dm = np.diff(t.landsat_mean_C), np.diff(t.modis_day_mean_C)
    r_d, p_d = stats.pearsonr(da, dm)
    sl_l = stats.theilslopes(t.landsat_mean_C, t.year)[0] * 10
    sl_m = stats.theilslopes(t.modis_day_mean_C, t.year)[0] * 10
    print(f"\nSUMMARY ({len(t)} of {len(t_all)} years compared; skipped: {sorted(set(t_all.year) - set(t.year))})")
    print(f"  spatial r: median {t.spatial_r.median():.2f} (range {t.spatial_r.min():.2f} to {t.spatial_r.max():.2f})")
    print(f"  offset MODIS - Landsat: mean {t.offset_modis_minus_landsat_C.mean():+.2f} C, "
          f"SD across years {t.offset_modis_minus_landsat_C.std():.2f} C")
    print("  offset by sensor:", t.groupby("sensor").offset_modis_minus_landsat_C.mean().round(2).to_dict())
    print(f"  yearly means: r {r_t:.2f} (p {p_t:.3f}); year-to-year changes: r {r_d:.2f} (p {p_d:.3f})")
    print(f"  Sen slope 2003-2025: Landsat {sl_l:+.2f} C/decade, MODIS day {sl_m:+.2f} C/decade")
    print(f"\nWrote {OUT_TABLE.relative_to(ROOT)} and {OUT_CELLS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
