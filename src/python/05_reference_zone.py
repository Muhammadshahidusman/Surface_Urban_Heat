"""
05_reference_zone.py | Riyadh SUHI | Phase 4 setting (D-31)

Rural reference zone for SUHI intensity (built-up LST minus reference LST): pixels that are Barren in
all four corrected LULC maps (lulc.analysis_map, D-30) and lie between suhi.ring_inner_m and
suhi.ring_outer_m from the nearest Built-up pixel of the reference-edge epoch (2025), inside the AOI.
One fixed zone for 1989-2025, so later urbanisation cannot enter the reference.

Inputs:  lulc.analysis_map (all epochs), paths.boundary_shp
Outputs: suhi.reference_zone_map (data/processed/suhi_reference_zone.tif; 1 = reference, 0 = not)
         outputs/tables/T_reference_zone.csv  zone area, stable-barren area, distance limits
Run:  python src/python/05_reference_zone.py [--root DIR]
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import geometry_mask
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    lc, su = CFG["lulc"], CFG["suhi"]
    codes = {v: int(k) for k, v in lc["classes"].items()}
    res = CFG["landsat"]["scale_m"]
    px_km2 = res ** 2 / 1e6

    stable, inside = None, None
    for y in lc["epochs"]:
        tag = f"{EPOCH_ID[y]}_{y}"
        with rasterio.open(root / lc["analysis_map"].format(tag=tag)) as r:
            m = r.read(1)
            prof = r.profile
            if inside is None:
                aoi = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
                inside = geometry_mask(aoi.geometry, out_shape=m.shape, transform=r.transform, invert=True)
                stable = inside.copy()
        stable &= m == codes["barren"]
        if y == su["reference_edge_epoch"]:
            built = (m == codes["built_up"]) & inside
    dist = ndi.distance_transform_edt(~built) * res        # metres to the nearest built-up pixel
    zone = stable & (dist >= su["ring_inner_m"]) & (dist <= su["ring_outer_m"])

    prof.update(dtype="uint8", compress="lzw", nodata=None)
    with rasterio.open(root / su["reference_zone_map"], "w", **prof) as w:
        w.write(zone.astype(np.uint8), 1)
    t = pd.DataFrame([dict(edge_epoch=su["reference_edge_epoch"], ring_inner_m=su["ring_inner_m"],
                           ring_outer_m=su["ring_outer_m"], stable_barren_km2=stable.sum() * px_km2,
                           reference_zone_km2=zone.sum() * px_km2, aoi_km2=inside.sum() * px_km2)])
    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "T_reference_zone.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
