"""
02b_temporal_consistency.py | Riyadh SUHI | Phase 2 (D-30)

Temporal-consistency rule on the frozen LULC maps: a pixel that is Built-up in an earlier epoch and
Barren in a later epoch is reset to Built-up in the later epoch (built-up land does not revert to desert).
Built-up -> vegetation and built-up -> water are left as mapped (greening and new water bodies are possible).
The rule runs forward through the epochs, so "earlier" means any earlier epoch after correction.

Inputs:  lulc.frozen_map (data/processed/lulc_<TAG>.tif), paths.boundary_shp
Outputs: lulc.analysis_map  (data/processed/lulc_<TAG>_tc.tif, same grid and codes)
         outputs/tables/T_temporal_consistency.csv   pixels reset and class areas before/after, per epoch
         outputs/tables/T3_areas_tc.csv              mapped class areas of the corrected maps, all epochs
         outputs/tables/T3_builtup_change_tc.csv     built-up change between epochs (corrected maps)
Accuracy: none of the 2013 and 2025 reference points falls on a reset pixel, so the Olofsson / Stehman
(2014) accuracy and error-adjusted areas in T2_*.csv and T3_areas.csv apply unchanged (checked 2026-12-15).
Run:  python src/python/02b_temporal_consistency.py [--root DIR]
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
    lc = CFG["lulc"]
    rule = lc["temporal_consistency"]
    assert rule["rule"] == "barren_after_builtup_to_builtup", rule
    codes = {v: int(k) for k, v in lc["classes"].items()}
    bu, ba = codes["built_up"], codes["barren"]
    years = lc["epochs"]
    px_km2 = CFG["landsat"]["scale_m"] ** 2 / 1e6

    ever, inside, rows, areas = None, None, [], []
    for y in years:
        tag = f"{EPOCH_ID[y]}_{y}"
        with rasterio.open(root / lc["frozen_map"].format(tag=tag)) as r:
            m0 = r.read(1)
            prof = r.profile
            if inside is None:
                aoi = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
                inside = geometry_mask(aoi.geometry, out_shape=m0.shape, transform=r.transform, invert=True)
                ever = np.zeros(m0.shape, bool)
        m = m0.copy()
        reset = ever & (m0 == ba)
        m[reset] = bu
        ever |= m == bu
        prof.update(compress="lzw")
        with rasterio.open(root / lc["analysis_map"].format(tag=tag), "w", **prof) as w:
            w.write(m, 1)
        rows.append(dict(year=y, px_reset=int((reset & inside).sum()), km2_reset=(reset & inside).sum() * px_km2,
                         builtup_km2_frozen=((m0 == bu) & inside).sum() * px_km2,
                         builtup_km2_tc=((m == bu) & inside).sum() * px_km2,
                         barren_km2_frozen=((m0 == ba) & inside).sum() * px_km2,
                         barren_km2_tc=((m == ba) & inside).sum() * px_km2))
        for name, c in codes.items():
            areas.append(dict(year=y, epoch=tag, class_code=c, class_name=name,
                              mapped_km2_tc=((m == c) & inside).sum() * px_km2))
    tcs = pd.DataFrame(rows)
    tcs.to_csv(out / "T_temporal_consistency.csv", index=False)
    ar = pd.DataFrame(areas)
    ar.to_csv(out / "T3_areas_tc.csv", index=False)

    b = ar[ar.class_code == bu].set_index("year")["mapped_km2_tc"]
    pairs = list(zip(years[:-1], years[1:])) + [(years[0], years[-1])]
    ch = pd.DataFrame([dict(period=f"{a}-{c}", builtup_start_km2=b[a], builtup_end_km2=b[c],
                            change_km2=b[c] - b[a], change_pct=100 * (b[c] / b[a] - 1),
                            annual_rate_pct=100 * ((b[c] / b[a]) ** (1 / (c - a)) - 1)) for a, c in pairs])
    ch.to_csv(out / "T3_builtup_change_tc.csv", index=False)
    pd.set_option("display.width", 160)
    print(tcs.round(2).to_string(index=False))
    print(ch.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
