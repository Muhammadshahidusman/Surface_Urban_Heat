"""
12_ancillary_download.py | Riyadh SUHI | Phase 5, task 5.1 inputs (D-13 item 9, D-38)

Downloads third-party predictor inputs into data/external/ (idempotent: existing files are kept).
  1. Copernicus DEM GLO-30 tiles (attribution.dem_tiles) from the public AWS bucket
     (same product as GEE COPERNICUS/DEM/GLO30)
  2. OpenStreetMap major roads (attribution.osm_major_road_classes and their _link roads) inside the
     AOI bounding box from the Overpass API, saved as GeoJSON lines (EPSG:4326) with the query date

Only the AOI bounding box and a generic client name are sent.
Run:  python src/python/12_ancillary_download.py [--root DIR]
Needs requests, geopandas, shapely, pyyaml.
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import geopandas as gpd
import requests
import yaml
from shapely.geometry import LineString

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
UA = {"User-Agent": "research-lst-analysis/1.0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    at = CFG["attribution"]

    # 1. DEM tiles
    ddir = root / at["dem_dir"]
    ddir.mkdir(parents=True, exist_ok=True)
    for t in at["dem_tiles"]:
        f = ddir / f"Copernicus_DSM_COG_10_{t}_DEM.tif"
        if f.exists() and f.stat().st_size > 0:
            print("keep", f.name)
            continue
        r = requests.get(at["dem_url"].format(tile=t), headers=UA, timeout=300)
        if r.status_code == 404:
            print("no tile (sea or void):", t)
            continue
        r.raise_for_status()
        f.write_bytes(r.content)
        print("got", f.name, f"{len(r.content) / 1e6:.1f} MB")

    # 2. OSM major roads
    fo = root / at["osm_file"]
    if fo.exists():
        print("keep", fo.name)
        return
    fo.parent.mkdir(parents=True, exist_ok=True)
    pad = at["osm_bbox_pad_deg"]   # roads just outside the AOI still set distances near its edge
    w, s, e, n = gpd.read_file(root / CFG["paths"]["boundary_shp"]).to_crs(4326).total_bounds + [-pad, -pad, pad, pad]
    cls = "|".join(at["osm_major_road_classes"])
    q = (f'[out:json][timeout:300];way["highway"~"^({cls})(_link)?$"]'
         f'({s:.4f},{w:.4f},{n:.4f},{e:.4f});out geom;')
    js = None
    for attempt in range(3):
        for url in at["osm_overpass_urls"]:
            try:
                r = requests.post(url, data={"data": q}, headers=UA, timeout=600)
                r.raise_for_status()
                js = r.json()
                break
            except (requests.RequestException, ValueError) as err:
                print(f"attempt {attempt + 1}, {url}: {err}")
        if js is not None:
            break
        time.sleep(60)
    if js is None:
        raise SystemExit("Overpass unavailable; rerun later (DEM tiles already kept)")
    rows = [dict(osm_id=el["id"], highway=el["tags"].get("highway"),
                 geometry=LineString([(p["lon"], p["lat"]) for p in el["geometry"]]))
            for el in js["elements"] if el["type"] == "way" and len(el.get("geometry", [])) > 1]
    g = gpd.GeoDataFrame(rows, crs=4326)
    g.to_file(fo, driver="GeoJSON")
    meta = dict(query=q, osm_base=js.get("osm3s", {}).get("timestamp_osm_base"),
                downloaded=dt.datetime.now().isoformat(timespec="seconds"), n_ways=len(g))
    (fo.parent / "riyadh_major_roads_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"got {len(g)} road ways; OSM base {meta['osm_base']}")
    print(g.highway.value_counts().to_string())


if __name__ == "__main__":
    main()
