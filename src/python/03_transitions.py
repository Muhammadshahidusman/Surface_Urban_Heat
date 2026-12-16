"""
03_transitions.py | Riyadh SUHI | Phase 2, task 2.6 (D-29: mapped maps, no area adjustment; D-30: corrected maps)

Land-cover transition matrices, gains, losses, persistence, net change and swap
(Pontius et al., 2004) for each 12-year interval and for 1989-2025.

Inputs (src/config.yaml):
  lulc.analysis_map          temporally consistent LULC maps (D-30; data/processed/lulc_<TAG>_tc.tif), same 30 m grid
  paths.boundary_shp         AOI polygon (EPSG:3857), rasterised on the map grid by pixel centre
                             (same rule as GEE clip())

Outputs (outputs/tables/):
  T_transitions_<A>_<B>.csv  area in km2, rows = class at A, columns = class at B
  T_transitions_summary.csv  per interval and class: start, end, persistence, gain, loss,
                             net change, swap, gain from barren, annual rate of change
  T_transitions_nodata.csv   AOI pixels left out because a map has no class (value 0)
Run after 02b_temporal_consistency.py:  python src/python/03_transitions.py [--root DIR]
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import geometry_mask

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)

    classes = [int(c) for c in CFG["lulc"]["classes"]]
    names = {int(c): v for c, v in CFG["lulc"]["classes"].items()}
    years = CFG["lulc"]["epochs"]
    px_km2 = CFG["landsat"]["scale_m"] ** 2 / 1e6

    maps, grid = {}, None
    for y in years:
        f = root / CFG["lulc"]["analysis_map"].format(tag=f"{EPOCH_ID[y]}_{y}")
        with rasterio.open(f) as r:
            g = (r.crs.to_epsg(), tuple(r.transform), r.shape)
            assert g[0] == int(CFG["crs"]["working"].split(":")[1]), f"{f}: CRS {g[0]}"
            assert grid is None or g == grid, f"{f}: grid differs from the first epoch"
            grid = g
            maps[y] = r.read(1)
    aoi = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
    inside = geometry_mask(aoi.geometry, out_shape=grid[2], transform=rasterio.Affine(*grid[1][:6]),
                           invert=True, all_touched=False)

    nod = pd.DataFrame([dict(year=y, aoi_px=int(inside.sum()),
                             no_class_px=int((inside & (maps[y] == 0)).sum())) for y in years])
    nod["no_class_km2"] = nod.no_class_px * px_km2
    nod.to_csv(out / "T_transitions_nodata.csv", index=False)

    pairs = list(zip(years[:-1], years[1:])) + [(years[0], years[-1])]
    summary = []
    for a, b in pairs:
        ok = inside & np.isin(maps[a], classes) & np.isin(maps[b], classes)
        code = maps[a][ok].astype(np.int32) * 10 + maps[b][ok]
        v, c = np.unique(code, return_counts=True)
        m = pd.DataFrame(0.0, index=classes, columns=classes)
        for vv, cc in zip(v, c):
            m.loc[vv // 10, vv % 10] = cc * px_km2
        m.index = [names[i] for i in classes]
        m.columns = [names[j] for j in classes]
        m.index.name = f"from_{a}"
        m.to_csv(out / f"T_transitions_{a}_{b}.csv")
        tot = m.values.sum()
        for i, k in enumerate(m.index):
            start, end, pers = m.iloc[i, :].sum(), m.iloc[:, i].sum(), m.iloc[i, i]
            gain, loss = end - pers, start - pers
            summary.append(dict(
                period=f"{a}-{b}", years=b - a, class_name=k, start_km2=start, end_km2=end,
                persistence_km2=pers, gain_km2=gain, loss_km2=loss, net_change_km2=end - start,
                swap_km2=2 * min(gain, loss), gain_from_barren_km2=m.loc["barren", k] if k != "barren" else 0.0,
                annual_rate_pct=100 * ((end / start) ** (1 / (b - a)) - 1) if start > 0 else np.nan,
                total_compared_km2=tot))
    s = pd.DataFrame(summary)
    s.to_csv(out / "T_transitions_summary.csv", index=False)

    pd.set_option("display.width", 170)
    print(nod.to_string(index=False))
    for a, b in pairs:
        print(f"\n{a}-{b} (km2)\n", pd.read_csv(out / f"T_transitions_{a}_{b}.csv", index_col=0).round(1))
    print(s.drop(columns=["total_compared_km2"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
