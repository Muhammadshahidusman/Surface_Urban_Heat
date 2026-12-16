"""Fig05_lst_maps.py: Figure 5, summer land surface temperature of the four epoch years.

Band figures.maps.lst_band (single-channel LST with ASTER GED emissivity) of the June to August median; identical
classes (figures.maps.lst_breaks_C) in all panels; panels titled by year only (D-42).

Inputs (Data/):  rasters/lst_summer_1989.tif, _2001, _2013, _2025, boundary/Riyadh_City.shp
Output:          Figures/lst_maps.pdf, Figures/lst_maps.png
Run:             python Fig05_lst_maps.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    F, M = cfg["figures"], cfg["figures"]["maps"]
    e = np.array(M["lst_breaks_C"], float)
    n = len(e) + 1
    cm = fl.classed_cmap(M["lst_cmap"], n, 0.05, 1.0)
    cm.set_under(cm(0))
    cm.set_over(cm(n - 1))
    norm = BoundaryNorm(e, n, extend="both")
    fig, axes = fl.grid(F, 2, 2, 3149 / 4552, extra_h=0.8)
    for i, (y, tag) in enumerate(fl.epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["lst"]["landsat_dir"] / f"lst_summer_{y}.tif", M["lst_band"])
        inside = fl.inside_mask(gdf, a.shape, tr)
        ax = axes.flat[i]
        fl.draw_nodata(ax, inside, np.isfinite(a), ext, M["nodata_color"])
        a[~inside] = np.nan
        ax.imshow(np.ma.masked_invalid(a), extent=ext, cmap=cm, norm=norm, interpolation="nearest")
        fl.finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                      M["scale_bar_km"]["aoi"] if i == 2 else None)
    fl.colorbar_below(fig, cm, norm, e, "Summer LST (°C)", lambda t: f"{t:.0f}", F, y=0.07)
    fig.legend(handles=[Patch(facecolor=M["nodata_color"], label="No data")],
               loc="upper left", bbox_to_anchor=(0.01, 0.075))
    fl.projection_note(fig, F, "June to August median; single-channel LST with ASTER GED emissivity.")
    fl.save(fig, root, cfg, "lst_maps", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
