# Surface Urban Heat in Riyadh, 1989 to 2025

Code for the paper *Land Cover Change and Machine Learning Attribution of Surface Urban Heat in Riyadh,
Saudi Arabia* (Muhammad Shahid Usman; manuscript in preparation for *Urban Climate*).

The workflow builds a validated land use and land cover (LULC) record for four epochs (1989, 2001, 2013, 2025)
and a summer land surface temperature (LST) record for every year from 1989 to 2025 from Landsat Collection 2
Level-2 data. It separates the daytime surface urban cool island from the night-time heat island with MODIS Aqua
(MYD11A2), and attributes LST to land cover and urban form with Random Forest and XGBoost, SHAP and spatial block
cross-validation.

## Contents

| Folder | Content |
|---|---|
| `src/config.yaml` | every path, year, threshold and parameter used by the scripts |
| `src/gee/` | Google Earth Engine scripts (JavaScript): scene inventory, LULC classification per epoch, reference sample, Landsat and MODIS LST, predictor composites |
| `src/python/` | numbered Python scripts: accuracy and error-adjusted areas, transitions, LST validation, thermal zones, SUHI series, trends, hot spots, predictors, models and SHAP, figures |
| `src/PaperFig_src/` | one script per figure of the paper (Figures 1 to 14 and S1), with its own README |
| `env/environment.yml` | Python environment |

## Method in brief

- Landsat 5 TM, 7 ETM+, 8 OLI/TIRS and 9 OLI-2/TIRS-2, Collection 2 Level-2, June to August; QA_PIXEL cloud and
  shadow mask; working projection WGS 84 / UTM zone 38N (EPSG:32638).
- LULC: Random Forest (500 trees), four classes, 3 x 3 majority filter, temporal consistency rule; accuracy and
  error-adjusted areas with 95% confidence intervals (Olofsson et al., 2014).
- LST: single-channel algorithm with ASTER GED v3 emissivity; checked against the Collection 2 surface temperature
  product and MODIS MYD11A2.
- Analysis: thermal zones from a normalised UHI index, SUHI intensity, Mann-Kendall and Sen's slope trends,
  Getis-Ord Gi* hot spots and their persistence.
- Attribution: Random Forest and XGBoost regression with nested spatial block cross-validation (10 km blocks),
  SHAP importance, dependence and thresholds, compared between epochs and between day and night.

## Running

1. `conda env create -f env/environment.yml` and `conda activate riyadh-suhi`.
2. Authenticate Earth Engine (`earthengine authenticate`) and set the study-area asset in `src/config.yaml`.
3. Run the Earth Engine scripts in `src/gee/` in numeric order; exports go to Google Drive and are copied into
   `data/interim/`.
4. Run the Python scripts in `src/python/` in numeric order (`python src/python/NN_name.py`). Each script reads
   its settings from `src/config.yaml`; random seed 42 throughout.
5. Figures: `python src/PaperFig_src/run_all.py` (needs the figure data package, see below).

## Data

Input data are public: Landsat Collection 2 and MODIS MYD11A2 (USGS / NASA, via Google Earth Engine), ASTER GED
v3, Copernicus GLO-30 DEM, OpenStreetMap, Natural Earth and simplemaps.com administrative boundaries. Derived data
(maps, tables) and the figure data package are not in this repository; they will be released with the published
paper.

## Licence

Code: MIT licence (see `LICENSE`). Third-party data keep their own licences.

## Citation

TODO: citation and DOI after publication.
