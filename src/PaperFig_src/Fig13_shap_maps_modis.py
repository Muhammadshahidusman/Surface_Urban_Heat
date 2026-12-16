"""Fig13_shap_maps_modis.py: Figure 13, maps of per-cell SHAP values (°C), MODIS 1 km, day and night,
2013 and 2025.

Same design as Figure 12 (drawing code in Fig12_shap_maps_landsat.draw_shap_maps); rows and columns from
figures.shap_maps.modis.

Inputs (Data/):  rasters/shap_modis1km_2013_day.tif, _2013_night, _2025_day, _2025_night, boundary/Riyadh_City.shp
Output:          Figures/shap_maps_modis.pdf, Figures/shap_maps_modis.png
Run:             python Fig13_shap_maps_modis.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import Fig12_shap_maps_landsat as fig12  # noqa: E402


def main(root=ROOT):
    return fig12.main(root, name="modis")


if __name__ == "__main__":
    main()
