"""figlib.py: shared helpers of the figure scripts in this folder (Fig01_*.py to FigS1_*.py).

Same code as src/python/figlib.py, plus the layout helpers of src/python/17_shap_figures.py (SHAP charts),
19_fig_maps.py (map grids) and 20_fig_charts.py (charts), so that every figure script here only holds the
drawing code of its own figure. All styling comes from config.yaml (figures.*) in this folder.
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
from matplotlib.colors import ListedColormap  # noqa: E402

MM = 1 / 25.4
HERE = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------- configuration
def load_cfg(root=HERE):
    """config.yaml of this folder (written by src/python/24_paperfig_package.py)."""
    return yaml.safe_load(open(pathlib.Path(root) / "config.yaml", encoding="utf-8"))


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


def save(fig, root, cfg, name, written):
    """Write the figure in every format of figures.formats to paths.figures (Figures/ in this folder)."""
    F = cfg["figures"]
    d = pathlib.Path(root) / cfg["paths"]["figures"]
    d.mkdir(parents=True, exist_ok=True)
    for fmt in F["formats"]:
        p = d / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        written.append(p)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- data access
def aoi(root, cfg):
    """Study-area boundary, reprojected to the working CRS (EPSG:32638)."""
    return gpd.read_file(pathlib.Path(root) / cfg["paths"]["boundary_shp"]).to_crs(cfg["crs"]["working"])


def read(path, band=1):
    """One band (number or description) as float with nodata as NaN, its transform and its extent."""
    with rasterio.open(path) as r:
        b = band if isinstance(band, int) else list(r.descriptions).index(band) + 1
        a = r.read(b).astype(float)
        if r.nodata is not None and not np.isnan(r.nodata):
            a[a == r.nodata] = np.nan
        return a, r.transform, [r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top]


def inside_mask(gdf, shape, transform):
    return features.rasterize([(g, 1) for g in gdf.geometry], out_shape=shape, transform=transform,
                              fill=0).astype(bool)


def epoch_tags(cfg):
    return [(y, f"E{i + 1}_{y}") for i, y in enumerate(cfg["lulc"]["epochs"])]


# ---------------------------------------------------------------------------------------------- map furniture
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
    """Left-aligned bold title with the panel letter, e.g. '(a) 1989'."""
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
    """Method notes are kept out of the figures (they go in the captions); set figures.show_notes: true in
    config.yaml to print them under the figure for drafting."""
    if not F.get("show_notes", False):
        return
    fig.text(0.01, -0.005, "WGS 84 / UTM zone 38N (EPSG:32638); north up." + (" " + extra if extra else ""),
             color=F["colors"]["ink_secondary"], fontsize=F["font_size"] - 0.5, va="top")


# ---------------------------------------------------------------------------------------------- map grids
def grid(F, nrow, ncol, aspect, width_mm=None, extra_h=0.6, wspace=0.03, hspace=0.12, title_in=0.22):
    """Panels sized to the map aspect so no white space is left between rows; extra_h (inches) is kept
    free at the bottom for legends and notes, title_in above each row for panel titles."""
    w = (width_mm or F["width_double_mm"]) * MM
    pw = w * 0.99 / (ncol + wspace * (ncol - 1))
    ph = pw * aspect
    H = nrow * (ph + title_in) + extra_h
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, H), squeeze=False,
                             gridspec_kw=dict(left=0.005, right=0.995, top=1 - title_in / H,
                                              bottom=extra_h / H, wspace=wspace, hspace=title_in / ph))
    return fig, axes


def draw_nodata(ax, inside, valid, ext, color):
    """Grey layer for cells inside the study area without a value."""
    m = inside & ~valid
    ax.imshow(np.where(m, 1.0, np.nan), extent=ext, cmap=ListedColormap([color]), vmin=0, vmax=1,
              interpolation="nearest")


def classed_cmap(name, n, lo=0.0, hi=1.0):
    cm = ListedColormap(plt.get_cmap(name)(np.linspace(lo, hi, n)))
    cm.set_bad((0, 0, 0, 0))
    return cm


def finish_map(ax, gdf, F, ext, i, title=None, bar_km=None, corner="lower left"):
    outline(ax, gdf, F)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    map_axes(ax)
    panel_title(ax, i, title)
    if bar_km:
        scale_bar(ax, ext, bar_km, F, corner=corner)


def colorbar_below(fig, cm, norm, edges, label, fmt, F, y=0.05):
    cax = fig.add_axes([0.25, y, 0.5, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cm, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=edges, extend="both", extendfrac=0.06)
    cb.ax.set_xticklabels([fmt(t) for t in edges])
    style_cbar(cb, F, label)


# ---------------------------------------------------------------------------------------------- charts
def sen_line(t, y, slope_per_decade):
    """Sen's slope line: slope per year = slope per decade / 10, intercept = median(y - slope * t)."""
    b = slope_per_decade / 10.0
    ok = np.isfinite(y)
    a = np.median(y[ok] - b * t[ok])
    return a + b * t


def tint(hex_, f):
    """Mix a colour with white (f = share of white)."""
    r, g, b = (int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def clean(ax, c, title):
    ax.grid(axis="y", color=c["grid"], linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontweight="bold")


def ribbon(ax, x0, x1, a0, a1, b0, b1, color, alpha):
    """Smooth band from [a0, a1] at x0 to [b0, b1] at x1 (cubic smoothstep edges)."""
    t = np.linspace(0, 1, 60)
    sm = t * t * (3 - 2 * t)
    x = x0 + (x1 - x0) * t
    top = a1 + (b1 - a1) * sm
    bot = a0 + (b0 - a0) * sm
    ax.fill_between(x, bot, top, color=color, alpha=alpha, linewidth=0, zorder=1)


# ---------------------------------------------------------------------------------------------- SHAP charts
EPOCHS = ["1989", "2001", "2013", "2025"]
GAP = 0.55                     # extra space between predictor rows and group rows


def shap_setup(F):
    setup(F)
    plt.rcParams["svg.fonttype"] = "none"


def shap_rows(groups):
    """Plot order: predictors grouped (config order), then the four group totals."""
    order = [p for g in groups.values() for p in g]
    return order + [f"group:{g}" for g in groups]


def label_of(key, F):
    if key.startswith("group:"):
        return F["group_labels"][key[6:]]
    return F["predictor_labels"][key]


def ypos(keys):
    """y positions top-down, with one gap before the group totals."""
    out, y, prev = {}, 0.0, False
    for k in keys:
        g = k.startswith("group:")
        if g and not prev:
            y += GAP
        out[k] = y
        y += 1.0
        prev = g
    return out


def row_labels(ax, pos, F, show=True):
    c = F["colors"]
    if not show:                      # shared y axis: hide, never clear, the labels
        ax.tick_params(axis="y", labelleft=False, length=0)
        return
    ax.set_yticks(list(pos.values()))
    ax.set_ylim(max(pos.values()) + 0.6, -0.6)
    ax.set_yticklabels([label_of(k, F) for k in pos])
    for t, k in zip(ax.get_yticklabels(), pos):
        if k.startswith("group:"):
            t.set_fontweight("bold")
            t.set_color(c["ink"])
    ax.tick_params(axis="y", length=0, pad=4)
