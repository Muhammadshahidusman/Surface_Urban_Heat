"""18_shap_maps.py: small-multiple maps of per-cell SHAP values (task 5.4, spatial view).

Reads outputs/maps/shap_<dataset>.tif (16_shap.py; one band per predictor and per predictor group, SHAP in C,
EPSG:32638) and the AOI boundary (paths.boundary_shp, EPSG:3857, reprojected to EPSG:32638).
Writes to paths.figures: shap_maps_landsat and shap_maps_modis, one file per format in figures.formats.

Design (cartography): one row per SHAP band, one column per dataset; classes are defined, symmetric about
zero and identical along a row (outer edge E from figures.shap_maps.<set>.rows, class edges E x
class_fractions), so panels in a row are directly comparable; rows have their own classes because the
predictors differ in magnitude by an order of magnitude. Diverging ColorBrewer ramp, neutral middle class
(|SHAP| < E/5). Cells inside the AOI without a valid value are grey with their own legend entry; outside
the AOI is white. North is up; projection and scale bar on the figure.

Run:  python src/python/18_shap_maps.py [--root DIR]
"""
import argparse
import pathlib

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import yaml
from rasterio import features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MM = 1 / 25.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    cfg = yaml.safe_load(open(root / "src/config.yaml", encoding="utf-8"))
    F = cfg["figures"]
    M = F["shap_maps"]
    crs = cfg["crs"]["working"]
    figdir = root / cfg["paths"]["figures"]
    figdir.mkdir(parents=True, exist_ok=True)
    c = F["colors"]
    fl.setup(F)
    aoi = gpd.read_file(root / cfg["paths"]["boundary_shp"]).to_crs(crs)
    labels = dict(F["predictor_labels"], **{f"group_{k}": v for k, v in F["group_labels"].items()})
    fr = np.array(M["class_fractions"], float)
    written = []

    for name, S in (("landsat", M["landsat"]), ("modis", M["modis"])):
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
                with rasterio.open(root / cfg["paths"]["maps"] / f"shap_{ds}.tif") as r:
                    v = r.read(list(r.descriptions).index(band) + 1).astype(float)
                    inside = features.rasterize([(g, 1) for g in aoi.geometry], out_shape=v.shape,
                                                transform=r.transform, fill=0).astype(bool)
                    ext = [r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top]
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
        for fmt in F["formats"]:
            p = figdir / f"shap_maps_{name}.{fmt}"
            fig.savefig(p, bbox_inches="tight", facecolor="white")
            written.append(p)
        plt.close(fig)
    for p in written:
        print(p.relative_to(root))


if __name__ == "__main__":
    main()
