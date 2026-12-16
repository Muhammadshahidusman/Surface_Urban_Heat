"""FigS1_hotspot_maps_aoi.py: Supplementary Figure S1, Getis-Ord Gi* hot and cold spots over the whole study
area (the locked run, requirement 6).

Same layout as Figure 9 (drawing code in Fig09_hotspot_maps_urban.draw_hotspots), without the urban-core crop;
cells inside the study area without a value in figures.maps.nodata_color.

Inputs (Data/):  rasters/gi_1989.tif ... gi_2025.tif (band class), rasters/hotspot_frequency.tif,
                 rasters/hotspot_frequency_annual.tif, boundary/Riyadh_City.shp
Output:          Figures/hotspot_maps_aoi.pdf, Figures/hotspot_maps_aoi.png
Run:             python FigS1_hotspot_maps_aoi.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import Fig09_hotspot_maps_urban as fig09  # noqa: E402


def main(root=ROOT):
    return fig09.main(root, domain="aoi")


if __name__ == "__main__":
    main()
