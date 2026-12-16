"""figlib.py: shared helpers for the publication figure scripts (19_fig_maps.py, 20_fig_charts.py,
21_fig_study_area.py, 22_fig_workflow.py). Not a pipeline step; all styling comes from config figures.*.
"""
import pathlib

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import yaml
from rasterio import features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4


def load_cfg(root):
    return yaml.safe_load(open(pathlib.Path(root) / "src/config.yaml", encoding="utf-8"))


def setup(F):
    """Modern, low-ink style: no top / left / right spines, no tick marks, light value grid, left-aligned
    bold titles, recessive grey tick labels."""
    c = F["colors"]
    plt.rcParams.update({
        "font.family": F["font"], "font.size": F["font_size"], "axes.titlesize": F["font_size"] + 1,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 5,
        "axes.labelsize": F["font_size"], "xtick.labelsize": F["font_size"] - 0.5,
        "ytick.labelsize": F["font_size"] - 0.5, "legend.fontsize": F["font_size"] - 0.5,
        "axes.edgecolor": c["axis"], "axes.linewidth": 0.6, "axes.labelcolor": c["ink"], "text.color": c["ink"],
        "xtick.color": c["ink_secondary"], "ytick.color": c["ink_secondary"],
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": False, "grid.color": c["grid"], "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.handleheight": 0.9,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "savefig.dpi": F["dpi"],
    })


def aoi(root, cfg):
    return gpd.read_file(pathlib.Path(root) / cfg["paths"]["boundary_shp"]).to_crs(cfg["crs"]["working"])


def read(path, band=1):
    with rasterio.open(path) as r:
        b = band if isinstance(band, int) else list(r.descriptions).index(band) + 1
        a = r.read(b).astype(float)
        if r.nodata is not None and not np.isnan(r.nodata):
            a[a == r.nodata] = np.nan
        return a, r.transform, [r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top]


def inside_mask(gdf, shape, transform):
    return features.rasterize([(g, 1) for g in gdf.geometry], out_shape=shape, transform=transform,
                              fill=0).astype(bool)


def map_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)


def outline(ax, gdf, F, lw=0.4):
    gdf.boundary.plot(ax=ax, color=F["colors"]["ink_secondary"], linewidth=lw)


def scale_bar(ax, ext, km, F, north=True, corner="lower left"):
    """Segmented black / white scale bar labelled with its length, with an optional north arrow above it.
    corner "upper left" puts the pair in the top-left corner (for views where the lower left holds data)."""
    ink = F["colors"]["ink"]
    L = km * 1000
    W, H = ext[1] - ext[0], ext[3] - ext[2]
    x0, y0, h = ext[0] + 0.04 * W, ext[2] + 0.05 * H, 0.012 * H
    if corner == "upper left":
        y0 = ext[3] - 0.30 * H
    for k in range(4):
        ax.add_patch(plt.Rectangle((x0 + k * L / 4, y0), L / 4, h, facecolor=ink if k % 2 == 0 else "white",
                                   edgecolor=ink, linewidth=0.4, zorder=10))
    ax.text(x0 + L + 0.012 * W, y0 + h / 2, f"{km:g} km", ha="left", va="center",
            fontsize=F["font_size"] - 1.5, color=ink, zorder=10)
    if north:
        north_arrow(ax, x0 + 0.02 * W, y0 + 0.13 * H, 0.07 * H, F)


def north_arrow(ax, x, y, size, F):
    """Minimal half-filled arrow with an N; (x, y) is the arrow base in data units."""
    ink = F["colors"]["ink"]
    w = size * 0.32
    ax.add_patch(plt.Polygon([(x - w, y), (x, y + size), (x, y + size * 0.3)], closed=True, facecolor="white",
                             edgecolor=ink, linewidth=0.5, zorder=10))
    ax.add_patch(plt.Polygon([(x + w, y), (x, y + size), (x, y + size * 0.3)], closed=True, facecolor=ink,
                             edgecolor=ink, linewidth=0.5, zorder=10))
    ax.text(x, y + size * 1.08, "N", ha="center", va="bottom", fontsize=F["font_size"] - 1, fontweight="bold",
            color=ink, zorder=10)


def panel_title(ax, i, title=None, F=None):
    """Left-aligned bold title with the panel letter, e.g. '(a) 1989: Late-1980s baseline'."""
    ax.set_title(f"({chr(97 + i)})" + (f" {title}" if title else ""), loc="left", fontweight="bold")


def panel_letter(ax, i):
    panel_title(ax, i)


def style_cbar(cb, F, label=None):
    """Thin, frameless colour bar with the label above it."""
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(which="both", length=0, pad=2, labelsize=F["font_size"] - 1, colors=F["colors"]["ink_secondary"])
    if label:
        if cb.orientation == "horizontal":
            cb.ax.set_title(label, fontsize=F["font_size"] - 0.5, fontweight="normal", loc="center", pad=3)
        else:
            cb.set_label(label, fontsize=F["font_size"] - 0.5)


def projection_note(fig, F, extra=""):
    """Method notes are kept out of the figures (they go in the captions, manuscript/figure-list.md);
    set figures.show_notes: true to print them under the figure for drafting."""
    if not F.get("show_notes", False):
        return
    fig.text(0.01, -0.005, "WGS 84 / UTM zone 38N (EPSG:32638); north up." + (" " + extra if extra else ""),
             color=F["colors"]["ink_secondary"], fontsize=F["font_size"] - 0.5, va="top")


def save(fig, root, cfg, name, written):
    F = cfg["figures"]
    d = pathlib.Path(root) / cfg["paths"]["figures"]
    d.mkdir(parents=True, exist_ok=True)
    for fmt in F["formats"]:
        p = d / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        written.append(p)
    plt.close(fig)
