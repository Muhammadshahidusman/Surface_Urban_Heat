"""Fig07_lst_trend_maps.py: Figure 7, per-pixel trend of summer LST, 1989 to 2025 (without 2003 and 2010).

(a) Sen's slope per decade relative to the study-area mean (lead, D-35); (b) absolute Sen's slope. Pixels
without a significant Mann-Kendall trend (|z| <= 1.96) in figures.maps.nonsig_color.

Inputs (Data/):  rasters/lst_sen_slope_relative.tif, rasters/lst_sen_slope_absolute.tif
                 (bands sen_slope_C_per_decade and sig), boundary/Riyadh_City.shp
Output:          Figures/lst_trend_maps.pdf, Figures/lst_trend_maps.png
Run:             python Fig07_lst_trend_maps.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    F, M = cfg["figures"], cfg["figures"]["maps"]
    fig, axes = fl.grid(F, 1, 2, 3149 / 4552, extra_h=1.0, wspace=0.06)
    titles = {"relative": "Relative to study-area mean", "absolute": "Absolute"}
    for i, var in enumerate(M["trend_variants"]):
        p = root / cfg["paths"]["maps"] / cfg["pixel_trend"]["out_name"].format(variant=var)
        s, tr, ext = fl.read(p, "sen_slope_C_per_decade")
        sig, _, _ = fl.read(p, "sig")
        inside = fl.inside_mask(gdf, s.shape, tr)
        e = np.array(M[f"trend_{var}_breaks"], float)
        n = len(e) + 1
        if var == "relative":
            cm = fl.classed_cmap("RdBu_r", n, 0.05, 0.95)
        else:
            cm = fl.classed_cmap(M["lst_cmap"], n, 0.1, 1.0)
        cm.set_under(cm(0))
        cm.set_over(cm(n - 1))
        norm = BoundaryNorm(e, n, extend="both")
        ax = axes[0, i]
        fl.draw_nodata(ax, inside, np.isfinite(s), ext, M["nodata_color"])
        ns = inside & np.isfinite(s) & (sig == 0)
        ax.imshow(np.where(ns, 1.0, np.nan), extent=ext, cmap=ListedColormap([M["nonsig_color"]]), vmin=0, vmax=1,
                  interpolation="nearest")
        v = np.where(inside & np.isfinite(s) & (sig != 0), s, np.nan)
        ax.imshow(np.ma.masked_invalid(v), extent=ext, cmap=cm, norm=norm, interpolation="nearest")
        fl.finish_map(ax, gdf, F, ext, i, titles.get(var, var), M["scale_bar_km"]["aoi"] if i == 0 else None)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.12, 0.8 * pos.width, 0.03])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=norm), cax=cax, orientation="horizontal",
                          ticks=e, extend="both", extendfrac=0.06)
        cb.ax.set_xticklabels([f"{t:+.2g}" if var == "relative" else f"{t:.1f}" for t in e])
        fl.style_cbar(cb, F, "Sen's slope (°C per decade)")
    fig.legend(handles=[Patch(facecolor=M["nonsig_color"], label="Not significant"),
                        Patch(facecolor=M["nodata_color"], label="No data")],
               loc="lower left", bbox_to_anchor=(0.01, 0.005), ncol=2)
    fl.projection_note(fig, F, "Mann-Kendall test and Sen's slope per pixel, 1989 to 2025 without 2003 and 2010.")
    fl.save(fig, root, cfg, "lst_trend_maps", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
