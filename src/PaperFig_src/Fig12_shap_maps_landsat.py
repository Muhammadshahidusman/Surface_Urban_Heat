"""Fig12_shap_maps_landsat.py: Figure 12, maps of per-cell SHAP values (°C), Landsat 90 m, four epochs.

One row per SHAP band (figures.shap_maps.landsat.rows), one column per dataset (figures.shap_maps.landsat.datasets).
Classes are symmetric about zero and identical along a row (outer edge E of the row x class_fractions), so
panels in a row are directly comparable; diverging ramp figures.shap_maps.cmap with a neutral middle class.
Inside the study area without a value: grey (own legend entry); outside: white.
draw_shap_maps() is also used by Fig13_shap_maps_modis.py.

Inputs (Data/):  rasters/shap_landsat90_1989.tif ... shap_landsat90_2025.tif (one band per predictor and
                 per predictor group, described by name), boundary/Riyadh_City.shp
Output:          Figures/shap_maps_landsat.pdf, Figures/shap_maps_landsat.png
Run:             python Fig12_shap_maps_landsat.py
"""
import pathlib
import sys

import numpy as np
import rasterio

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MM = fl.MM


def draw_shap_maps(root, cfg, name, written):
    """name "landsat" (Figure 12) or "modis" (Figure 13)."""
    F = cfg["figures"]
    M = F["shap_maps"]
    S = M[name]
    c = F["colors"]
    aoi = fl.aoi(root, cfg)
    labels = dict(F["predictor_labels"], **{f"group_{k}": v for k, v in F["group_labels"].items()})
    fr = np.array(M["class_fractions"], float)

    rows, dss = list(S["rows"].items()), S["datasets"]
    ncol = len(dss)
    w = F["width_double_mm"] * MM
    with rasterio.open(root / cfg["paths"]["maps"] / f"shap_{dss[0]}.tif") as r0:
        asp = r0.height / r0.width
    panel_w = (w * 0.86) / ncol
    fig, axes = plt.subplots(len(rows), ncol + 1, figsize=(w, panel_w * asp * len(rows) + 0.7),
                             gridspec_kw=dict(width_ratios=[1] * ncol + [0.12], wspace=0.04, hspace=0.12))
    for i, (band, E) in enumerate(rows):
        edges = np.r_[-fr[::-1] * E, fr * E]
        n_cls = len(edges) + 1
        cmap = ListedColormap(plt.get_cmap(M["cmap"])(np.linspace(0.05, 0.95, n_cls)))
        cmap.set_bad((0, 0, 0, 0))                     # transparent: grey no-data layer shows through
        cmap.set_under(cmap(0))
        cmap.set_over(cmap(n_cls - 1))
        norm = BoundaryNorm(np.r_[-1e9, edges, 1e9], n_cls)
        for j, ds in enumerate(dss):
            ax = axes[i, j]
            v, tr, ext = fl.read(root / cfg["paths"]["maps"] / f"shap_{ds}.tif", band)
            inside = fl.inside_mask(aoi, v.shape, tr)
            nodata = inside & ~np.isfinite(v)
            v[~inside] = np.nan
            ax.imshow(np.where(nodata, 1.0, np.nan), extent=ext, cmap=ListedColormap([M["nodata_color"]]),
                      vmin=0, vmax=1, interpolation="nearest")
            ax.imshow(np.ma.masked_invalid(v), extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
            aoi.boundary.plot(ax=ax, color=c["ink_secondary"], linewidth=0.4)
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            fl.panel_title(ax, i * ncol + j, S["titles"][j] if i == 0 else None)
            ax.set_xlabel("")
            ax.set_ylabel(labels[band] if j == 0 else "", color=c["ink"])
            if i == len(rows) - 1 and j == 0:            # scale bar and north arrow
                fl.scale_bar(ax, ext, M["scale_bar_km"], F)
        cax = axes[i, -1]
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=BoundaryNorm(np.r_[edges[0] - E * 0.3, edges,
                                                                     edges[-1] + E * 0.3], n_cls))
        cb = fig.colorbar(sm, cax=cax, ticks=edges, spacing="uniform")
        cb.ax.set_yticklabels([f"{t:+.2g}" if t else "0" for t in edges])
        fl.style_cbar(cb, F, "SHAP (°C)")
    fig.legend(handles=[Patch(facecolor=M["nodata_color"], label="No data")],
               loc="lower left", bbox_to_anchor=(0.12, 0.0), ncol=1, frameon=False)
    fl.save(fig, root, cfg, f"shap_maps_{name}", written)


def main(root=ROOT, name="landsat"):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    written = []
    draw_shap_maps(root, cfg, name, written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
