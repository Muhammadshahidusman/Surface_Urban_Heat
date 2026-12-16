"""
24_paperfig_package.py | Riyadh SUHI | Writing phase

Fills the stand-alone figure package src/PaperFig_src so that the 15 figures of the paper (Figures 1 to 14 and
Supplementary Figure S1) can be redrawn from that folder alone, without the rest of the pipeline:
  - copies every input file the figure scripts read into src/PaperFig_src/Data (rasters, tables, vectors),
    file by file, unchanged (a file is copied again only when its size or modification time differs)
  - writes src/PaperFig_src/config.yaml: the keys of src/config.yaml that the figure scripts use, with the paths
    pointing into Data/ and the output folder set to Figures/
  - removes files in src/PaperFig_src/Data that no figure reads any more (copies only, never a source)
  - writes src/PaperFig_src/Data/MANIFEST.csv: one row per file with its source path, size, SHA-256 checksum,
    the script that produced it and the figures that use it

The figure scripts themselves (src/PaperFig_src/Fig01_*.py ... FigS1_*.py, figlib.py) are kept by hand; they
hold the same drawing code as src/python/17 to 22.

Run after any change to the figure inputs:  python src/python/24_paperfig_package.py
Needs pyyaml.
"""
import copy
import hashlib
import shutil
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "src/config.yaml", encoding="utf-8"))
PKG = ROOT / "src/PaperFig_src"
DATA = PKG / "Data"


def figure_inputs(c):
    """(source path, destination relative to the package, producer, figures) for every figure input."""
    P, at, ep = c["paths"], c["attribution"], c["lulc"]["epochs"]
    F = c["figures"]
    rows = []

    def add(src, dst, producer, figs):
        rows.append((Path(src), dst, producer, figs))

    stem = Path(P["boundary_shp"]).with_suffix("")
    for f in sorted(ROOT.glob(f"{stem.as_posix()}.*")):
        add(f, f"Data/boundary/{f.name}", "author (data/raw/boundary, read-only source)", "1-14, S1")
    loc = F["study_area"]["locator"]
    ne = Path(loc["countries_shp"]).with_suffix("")
    for f in sorted(ROOT.glob(f"{ne.as_posix()}.*")):
        add(f, f"Data/natural_earth/{f.name}", "Natural Earth 1:10m admin-0 countries v5.1.1 (download)", "1")
    rg = Path(loc["regions_shp"])
    for f in sorted(ROOT.glob(f"{rg.with_suffix('').as_posix()}.*")) + [ROOT / rg.parent / "license_gis.txt"]:
        add(f, f"Data/regions/{f.name}", "simplemaps.com Saudi Arabia regions, CC BY 4.0 (data/raw/boundary/sa_shp)", "1")
    add(ROOT / at["osm_file"], f"Data/osm/{Path(at['osm_file']).name}", "src/python/12_ancillary_download.py", "1")
    for t in at["dem_tiles"]:
        n = f"Copernicus_DSM_COG_10_{t}_DEM.tif"
        add(ROOT / at["dem_dir"] / n, f"Data/dem/{n}", "src/python/12_ancillary_download.py", "1")
    add(ROOT / P["maps"] / "hotspot_urban_domain.tif", "Data/rasters/hotspot_urban_domain.tif",
        "src/python/10_hotspots.py", "1, 9")
    rz = Path(c["suhi"]["reference_zone_map"])
    add(ROOT / rz, f"Data/rasters/{rz.name}", "src/python/05_reference_zone.py", "1")
    for i, y in enumerate(ep):
        tag = f"E{i + 1}_{y}"
        m = Path(c["lulc"]["analysis_map"].format(tag=tag))
        add(ROOT / m, f"Data/rasters/{m.name}", "src/python/02b_temporal_consistency.py", "3")
        add(ROOT / c["lst"]["landsat_dir"] / f"lst_summer_{y}.tif", f"Data/rasters/lst_summer_{y}.tif",
            "src/gee/05_lst_landsat.js", "5")
        add(ROOT / c["thermal_zones"]["zone_dir"] / f"zones_{y}.tif", f"Data/rasters/zones_{y}.tif",
            "src/python/06_thermal_zones.py", "8")
    for v in F["maps"]["trend_variants"]:
        n = c["pixel_trend"]["out_name"].format(variant=v)
        add(ROOT / P["maps"] / n, f"Data/rasters/{n}", "src/python/09_pixel_trends.py", "7")
    for sfx, fig in (("_urban", "9"), ("", "S1")):
        for y in c["hotspot"]["epochs"]:
            add(ROOT / P["maps"] / f"gi{sfx}_{y}.tif", f"Data/rasters/gi{sfx}_{y}.tif", "src/python/10_hotspots.py", fig)
        for kind in ("", "_annual"):
            n = f"hotspot_frequency{kind}{sfx}.tif"
            add(ROOT / P["maps"] / n, f"Data/rasters/{n}", "src/python/10_hotspots.py", fig)
    for key, fig in (("landsat", "12"), ("modis", "13")):
        for ds in F["shap_maps"][key]["datasets"]:
            add(ROOT / P["maps"] / f"shap_{ds}.tif", f"Data/rasters/shap_{ds}.tif", "src/python/16_shap.py", fig)
    T = ROOT / P["tables"]
    tables = [("T3_areas.csv", "src/python/02_accuracy_area.py", "4"),
              ("T3_areas_tc.csv", "src/python/02b_temporal_consistency.py", "4")]
    tables += [(f"T_transitions_{a}_{b}.csv", "src/python/03_transitions.py", "4") for a, b in zip(ep[:-1], ep[1:])]
    tables += [("T_suhi_series.csv", "src/python/07_suhi_series.py", "6"),
               ("T4_trends.csv", "src/python/08_trends.py", "6")]
    tables += [(f"T_suhi_series_fixed{e}.csv", f"src/python/07_suhi_series.py --fixed-epoch {e}", "6")
               for e in c["suhi"]["figure_fixed_map_epochs"]]
    tables += [("T5_shap_importance.csv", "src/python/16_shap.py", "10"),
               ("T_shap_change.csv", "src/python/16_shap.py", "11"),
               ("T5_shap_dependence.csv", "src/python/16_shap.py", "14"),
               ("T5_shap_thresholds.csv", "src/python/16_shap.py", "14")]
    for n, prod, fig in tables:
        add(T / n, f"Data/tables/{n}", prod, fig)
    rs = c["suhi"]["reference_sensitivity"]
    for k in ("series_table", "trend_table"):
        add(ROOT / rs[k], f"Data/tables/{Path(rs[k]).name}", "src/python/07b_suhi_reference_sensitivity.py", "6")
    return rows


def package_config(c):
    """Only the keys the figure scripts read, with paths re-pointed into Data/ (relative to the package)."""
    k = copy.deepcopy
    at, rs = c["attribution"], c["suhi"]["reference_sensitivity"]
    out = {
        "crs": k(c["crs"]),
        "paths": {"tables": "Data/tables", "maps": "Data/rasters", "boundary_shp": "Data/boundary/"
                  + Path(c["paths"]["boundary_shp"]).name, "figures": "Figures"},
        "lulc": {"epochs": k(c["lulc"]["epochs"]), "epoch_titles": k(c["lulc"]["epoch_titles"]),
                 "analysis_map": "Data/rasters/" + Path(c["lulc"]["analysis_map"]).name,
                 "rf_trees": c["lulc"]["rf_trees"], "majority_filter_kernel": c["lulc"]["majority_filter_kernel"],
                 "reference_sample": {"gate": k(c["lulc"]["reference_sample"]["gate"])}},
        "lst": {"years": k(c["lst"]["years"]), "landsat_dir": "Data/rasters",
                "validation": {"gate_rmse_k": c["lst"]["validation"]["gate_rmse_k"]}},
        "modis": {"years": k(c["modis"]["years"])},
        "suhi": {"reference_zone_map": "Data/rasters/" + Path(c["suhi"]["reference_zone_map"]).name,
                 "figure_fixed_map_epochs": k(c["suhi"]["figure_fixed_map_epochs"]),
                 "reference_sensitivity": {"elevation_bin_m": rs["elevation_bin_m"],
                                           "series_table": "Data/tables/" + Path(rs["series_table"]).name,
                                           "trend_table": "Data/tables/" + Path(rs["trend_table"]).name}},
        "thermal_zones": {"zone_dir": "Data/rasters"},
        "pixel_trend": {"out_name": c["pixel_trend"]["out_name"]},
        "hotspot": {"epochs": k(c["hotspot"]["epochs"]), "distance_band_m": c["hotspot"]["distance_band_m"]},
        "attribution": {"dem_dir": "Data/dem", "dem_tiles": k(at["dem_tiles"]),
                        "osm_file": "Data/osm/" + Path(at["osm_file"]).name,
                        "city_centre_lonlat": k(at["city_centre_lonlat"]), "cv_block_m": at["cv_block_m"],
                        "shap_groups": k(at["shap_groups"]), "modis_epochs": k(at["modis_epochs"]),
                        "threshold_predictors": k(at["threshold_predictors"])},
        "figures": k(c["figures"]),
    }
    loc = out["figures"]["study_area"]["locator"]
    loc["countries_shp"] = "Data/natural_earth/" + Path(loc["countries_shp"]).name
    loc["regions_shp"] = "Data/regions/" + Path(loc["regions_shp"]).name
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest, copied = [], 0
    for src, dst, producer, figs in figure_inputs(CFG):
        if not src.exists():
            raise FileNotFoundError(src)
        d = PKG / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        s = src.stat()
        if not d.exists() or d.stat().st_size != s.st_size or int(d.stat().st_mtime) != int(s.st_mtime):
            shutil.copy2(src, d)
            copied += 1
        manifest.append(dict(file=dst, source=src.relative_to(ROOT).as_posix(), bytes=s.st_size,
                             sha256=sha256(d), produced_by=producer, figures=figs))
    keep = {m["file"] for m in manifest} | {"Data/MANIFEST.csv"}
    stale = [f for f in DATA.rglob("*") if f.is_file() and f.relative_to(PKG).as_posix() not in keep]
    for f in stale:                                   # copies no figure reads any more (package files only)
        f.unlink()
    pd.DataFrame(manifest).to_csv(DATA / "MANIFEST.csv", index=False)
    head = ("# Configuration of the stand-alone figure package, written by src/python/24_paperfig_package.py\n"
            "# from src/config.yaml. Only the keys the figure scripts read; paths are relative to this folder.\n"
            "# Do not edit here: change src/config.yaml and run 24_paperfig_package.py again.\n")
    with open(PKG / "config.yaml", "w", encoding="utf-8") as fh:
        fh.write(head)
        yaml.safe_dump(package_config(CFG), fh, sort_keys=False, allow_unicode=True, width=110)
    total = sum(m["bytes"] for m in manifest)
    print(f"{len(manifest)} files ({total / 1e6:.0f} MB), {copied} copied, {len(stale)} stale removed; "
          f"manifest Data/MANIFEST.csv; config.yaml")


if __name__ == "__main__":
    main()
