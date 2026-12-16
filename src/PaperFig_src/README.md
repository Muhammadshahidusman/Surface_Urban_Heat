# Figure scripts for the paper

Land Cover Change and Machine Learning Attribution of Surface Urban Heat in Riyadh, Saudi Arabia

This folder holds what is needed to redraw every figure of the paper: one script per figure, the data each
script reads (`Data/`), the settings (`config.yaml`) and a shared helper module (`figlib.py`). It does not need
the rest of the project. Figures are written to `Figures/` as PDF (vector, fonts embedded) and PNG (600 dpi).

## Figures and scripts

| Figure | Script | Output file | Data read |
|---|---|---|---|
| 1 | `Fig01_study_area.py` | `study_area` | Natural Earth countries, Saudi regions, DEM tiles, OSM roads, urban core, reference zone |
| 2 | `Fig02_workflow.py` | `workflow` | `config.yaml` only |
| 3 | `Fig03_lulc_maps.py` | `lulc_maps` | `rasters/lulc_E*_tc.tif` |
| 4 | `Fig04_land_change.py` | `land_change` | `tables/T3_areas*.csv`, `tables/T_transitions_*.csv` |
| 5 | `Fig05_lst_maps.py` | `lst_maps` | `rasters/lst_summer_<year>.tif` |
| 6 | `Fig06_suhi_series.py` | `suhi_series` | `tables/T_suhi_series*.csv`, `tables/T4_trends*.csv`, `tables/T_suhi_reference_sensitivity.csv` |
| 7 | `Fig07_lst_trend_maps.py` | `lst_trend_maps` | `rasters/lst_sen_slope_{relative,absolute}.tif` |
| 8 | `Fig08_thermal_zone_maps.py` | `thermal_zone_maps` | `rasters/zones_<year>.tif` |
| 9 | `Fig09_hotspot_maps_urban.py` | `hotspot_maps_urban` | `rasters/gi_urban_<year>.tif`, `rasters/hotspot_frequency*_urban.tif`, `rasters/hotspot_urban_domain.tif` |
| 10 | `Fig10_shap_importance.py` | `shap_importance` | `tables/T5_shap_importance.csv` |
| 11 | `Fig11_shap_change.py` | `shap_change` | `tables/T_shap_change.csv` |
| 12 | `Fig12_shap_maps_landsat.py` | `shap_maps_landsat` | `rasters/shap_landsat90_<year>.tif` |
| 13 | `Fig13_shap_maps_modis.py` | `shap_maps_modis` | `rasters/shap_modis1km_<year>_<day/night>.tif` |
| 14 | `Fig14_shap_dependence.py` | `shap_dependence` | `tables/T5_shap_dependence.csv`, `tables/T5_shap_thresholds.csv` |
| S1 | `FigS1_hotspot_maps_aoi.py` | `hotspot_maps_aoi` | `rasters/gi_<year>.tif`, `rasters/hotspot_frequency*.tif` |

All map figures also read the study-area boundary (`Data/boundary/Riyadh_City.shp`, EPSG:3857, reprojected to
EPSG:32638 when read). Figures 9 and S1 share their drawing code (in `Fig09_hotspot_maps_urban.py`), as do
Figures 12 and 13 (in `Fig12_shap_maps_landsat.py`).

## Requirements

Python 3.11 or later with matplotlib, numpy, pandas, geopandas, rasterio, shapely, pyproj and pyyaml. The
figures were checked with Python 3.12.10, matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, geopandas 1.2.1,
rasterio 1.5.2, shapely 2.2.0, pyproj 3.8.0 and PyYAML 6.0.5. The figure font is Arial (`figures.font` in
`config.yaml`); without Arial, matplotlib falls back to another sans-serif font and text widths change
slightly.

## How to run

From this folder:

```
python run_all.py            # all 15 figures (about 9 minutes; the map figures take 15 to 80 s each)
python run_all.py 3 9 S1     # only Figures 3, 9 and S1
python Fig05_lst_maps.py     # one figure
```

Each script reads `config.yaml` and `Data/` relative to its own location, so it can be run from any working
directory.

## Data

`Data/` holds unchanged copies of the project files the scripts read (78 files, about 1.0 GB):

| Folder | Content |
|---|---|
| `boundary/` | study-area boundary shapefile |
| `dem/` | six Copernicus GLO-30 DEM tiles |
| `natural_earth/` | Natural Earth 1:10m admin-0 countries v5.1.1 (Figure 1 inset) |
| `osm/` | OpenStreetMap major roads (Overpass snapshot) |
| `regions/` | Saudi Arabia regions, simplemaps.com (2024, CC BY 4.0; licence file included) |
| `rasters/` | land-cover, LST, trend, thermal-zone, Gi* and SHAP rasters, EPSG:32638 |
| `tables/` | result tables (CSV) |

`Data/MANIFEST.csv` lists every file with its source path in the project, its size, its SHA-256 checksum,
the script that produced it and the figures that use it. To check that a copy is intact, compare its
checksum with the manifest.

## Keeping the package up to date

The scripts here are copies of the project's figure scripts (`src/python/17_shap_figures.py` to
`22_fig_workflow.py`), split into one file per figure. Do not edit `Data/` or `config.yaml` by hand. After a
result or a setting changes in the project, refresh both from the project root:

```
python src/python/24_paperfig_package.py
```

This copies only files whose size or date has changed, removes copies no figure reads any more, rewrites `Data/MANIFEST.csv` and writes `config.yaml`
from `src/config.yaml`. A change to the drawing code itself must be made in both the project script and the
matching script here.

## Confidentiality

The data and figures are unpublished. `Data/` and `Figures/` are excluded from version control; do not share
them before the paper is submitted.
