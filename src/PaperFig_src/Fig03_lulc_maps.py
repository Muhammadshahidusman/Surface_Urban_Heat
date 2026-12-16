"""Fig03_lulc_maps.py: Figure 3, temporally consistent land-cover maps of the four epochs.

Panels (a) 1989, (b) 2001, (c) 2013, (d) 2025 (year only, D-42); four classes coloured by figures.maps.lulc_colors;
inside the study area without a value in figures.maps.nodata_color.

Inputs (Data/):  rasters/lulc_E1_1989_tc.tif ... lulc_E4_2025_tc.tif, boundary/Riyadh_City.shp
Output:          Figures/lulc_maps.pdf, Figures/lulc_maps.png
Run:             python Fig03_lulc_maps.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    F, M = cfg["figures"], cfg["figures"]["maps"]
    codes = sorted(M["lulc_colors"])
    cm = ListedColormap([M["lulc_colors"][k] for k in codes])
    cm.set_bad((0, 0, 0, 0))
    fig, axes = fl.grid(F, 2, 2, 3149 / 4552, extra_h=0.45)
    for i, (y, tag) in enumerate(fl.epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["lulc"]["analysis_map"].format(tag=tag))
        inside = fl.inside_mask(gdf, a.shape, tr)
        ax = axes.flat[i]
        fl.draw_nodata(ax, inside, np.isin(a, codes), ext, M["nodata_color"])
        a[~np.isin(a, codes)] = np.nan
        ax.imshow(a, extent=ext, cmap=cm, vmin=codes[0] - 0.5, vmax=codes[-1] + 0.5, interpolation="nearest")
        fl.finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                      M["scale_bar_km"]["aoi"] if i == 2 else None)
    h = [Patch(facecolor=M["lulc_colors"][k], edgecolor=F["colors"]["ink_secondary"], linewidth=0.3,
               label=M["lulc_labels"][k]) for k in codes]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=len(h), handlelength=1.4)
    fl.projection_note(fig, F, "Temporally consistent maps (built-up never reverts to barren).")
    fl.save(fig, root, cfg, "lulc_maps", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
