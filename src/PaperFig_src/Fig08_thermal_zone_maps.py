"""Fig08_thermal_zone_maps.py: Figure 8, thermal zones of the four epoch years (D-33).

Zones of the normalised index z = (LST - summer mean) / summer standard deviation at 1 sigma steps; labels and
colour ramp from figures.maps.zone_labels and zone_cmap; panels titled by year only (D-42).

Inputs (Data/):  rasters/zones_1989.tif, _2001, _2013, _2025, boundary/Riyadh_City.shp
Output:          Figures/thermal_zone_maps.pdf, Figures/thermal_zone_maps.png
Run:             python Fig08_thermal_zone_maps.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    F, M = cfg["figures"], cfg["figures"]["maps"]
    labels = M["zone_labels"]
    cols = plt.get_cmap(M["zone_cmap"])(np.linspace(0.05, 0.95, len(labels)))
    cm = ListedColormap(cols)
    cm.set_bad((0, 0, 0, 0))
    fig, axes = fl.grid(F, 2, 2, 3149 / 4552, extra_h=0.55)
    for i, (y, tag) in enumerate(fl.epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["thermal_zones"]["zone_dir"] / f"zones_{y}.tif")
        inside = fl.inside_mask(gdf, a.shape, tr)
        ok = np.isfinite(a) & (a >= 1)
        ax = axes.flat[i]
        fl.draw_nodata(ax, inside, ok, ext, M["nodata_color"])
        a[~(ok & inside)] = np.nan
        ax.imshow(a, extent=ext, cmap=cm, vmin=0.5, vmax=len(labels) + 0.5, interpolation="nearest")
        fl.finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                      M["scale_bar_km"]["aoi"] if i == 2 else None)
    h = [Patch(facecolor=cols[k], label=labels[k]) for k in range(len(labels))]
    h.append(Patch(facecolor=M["nodata_color"], label="No data"))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.07), ncol=4)
    fl.projection_note(fig, F, "Zones of the normalised index z = (LST - summer mean) / summer standard deviation.")
    fl.save(fig, root, cfg, "thermal_zone_maps", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
