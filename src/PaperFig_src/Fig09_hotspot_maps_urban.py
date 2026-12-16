"""Fig09_hotspot_maps_urban.py: Figure 9, Getis-Ord Gi* hot and cold spots in the urban core (D-36).

Top row: Gi* class (|z| > 1.96) per epoch. Bottom row: persistence, (e) epochs as hot spot, (f) epochs as cold
spot, (g) share of summers as hot spot, (h) share of summers as cold spot. The view is cropped to the urban core
(rasters/hotspot_urban_domain.tif) plus figures.maps.urban_crop_margin_m, outlined by the core itself.
draw_hotspots() is also used by FigS1_hotspot_maps_aoi.py (the same figure for the whole study area).

Inputs (Data/):  rasters/gi_urban_1989.tif ... gi_urban_2025.tif (band class),
                 rasters/hotspot_frequency_urban.tif, rasters/hotspot_frequency_annual_urban.tif,
                 rasters/hotspot_urban_domain.tif, boundary/Riyadh_City.shp
Output:          Figures/hotspot_maps_urban.pdf, Figures/hotspot_maps_urban.png
Run:             python Fig09_hotspot_maps_urban.py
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


def draw_hotspots(root, cfg, gdf, written, domain):
    """domain "urban" (Figure 9) or "aoi" (Figure S1)."""
    F, M = cfg["figures"], cfg["figures"]["maps"]
    sfx = "_urban" if domain == "urban" else ""
    mdir = root / cfg["paths"]["maps"]
    g = M["gi_colors"]
    a0, tr, ext = fl.read(mdir / f"gi{sfx}_{cfg['hotspot']['epochs'][0]}.tif", "class")
    inside = fl.inside_mask(gdf, a0.shape, tr)
    if domain == "urban":
        dom, _, _ = fl.read(mdir / "hotspot_urban_domain.tif")
        rr, cc = np.where(dom > 0)
        res = tr.a
        mg = M["urban_crop_margin_m"]
        view = [ext[0] + cc.min() * res - mg, ext[0] + (cc.max() + 1) * res + mg,
                ext[3] - (rr.max() + 1) * res - mg, ext[3] - rr.min() * res + mg]
        bar = M["scale_bar_km"]["urban"]
    else:
        view, bar = ext, M["scale_bar_km"]["aoi"]
    asp = (view[3] - view[2]) / (view[1] - view[0])
    fig, axes = fl.grid(F, 2, 4, asp, extra_h=0.75)
    edge = gdf
    if domain == "urban":                    # outline the urban core instead of study-area fragments
        from rasterio import features as rf
        from shapely.geometry import shape
        import geopandas as gpd
        geoms = [shape(g) for g, v in rf.shapes((dom > 0).astype("uint8"), transform=tr) if v == 1]
        edge = gpd.GeoDataFrame(geometry=geoms, crs=gdf.crs)
    cm = ListedColormap([g["cold"], g["ns"], g["hot"]])
    cm.set_bad((0, 0, 0, 0))
    for i, y in enumerate(cfg["hotspot"]["epochs"]):
        a, _, _ = fl.read(mdir / f"gi{sfx}_{y}.tif", "class")
        ax = axes[0, i]
        if domain == "aoi":
            fl.draw_nodata(ax, inside, np.isfinite(a), ext, M["nodata_color"])
        ax.imshow(a, extent=ext, cmap=cm, vmin=-1.5, vmax=1.5, interpolation="nearest")
        fl.finish_map(ax, edge, F, view, i, str(y), bar if i == 0 else None,
                      "upper left" if domain == "urban" else "lower left")
    fe, _, _ = fl.read(mdir / f"hotspot_frequency{sfx}.tif", "hot_count")
    fc, _, _ = fl.read(mdir / f"hotspot_frequency{sfx}.tif", "cold_count")
    ah, _, _ = fl.read(mdir / f"hotspot_frequency_annual{sfx}.tif", "hot_count")
    ac, _, _ = fl.read(mdir / f"hotspot_frequency_annual{sfx}.tif", "cold_count")
    ny, _, _ = fl.read(mdir / f"hotspot_frequency_annual{sfx}.tif", "n_years")
    n_ep = len(cfg["hotspot"]["epochs"])
    panels = [(fe, "Reds", np.arange(-0.5, n_ep + 1), "Epochs as hot spot"),
              (fc, "Blues", np.arange(-0.5, n_ep + 1), "Epochs as cold spot"),
              (100 * ah / ny, "Reds", np.array([0, 25, 50, 75, 100.0]), "Summers as hot spot (%)"),
              (100 * ac / ny, "Blues", np.array([0, 25, 50, 75, 100.0]), "Summers as cold spot (%)")]
    for j, (v, cmn, e, lab) in enumerate(panels):
        ax = axes[1, j]
        n = len(e) - 1
        cmj = fl.classed_cmap(cmn, n, 0.08, 1.0)
        ax.imshow(np.ma.masked_invalid(v), extent=ext, cmap=cmj, norm=BoundaryNorm(e, n), interpolation="nearest")
        fl.finish_map(ax, edge, F, view, 4 + j, lab)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.045, 0.8 * pos.width, 0.018])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmj, norm=BoundaryNorm(e, n)), cax=cax, orientation="horizontal")
        if j < 2:
            cb.set_ticks(np.arange(0, n_ep + 1))
        else:
            cb.set_ticks(e)
            cb.ax.set_xticklabels(["0", "25", "50", "75", "100"])
        fl.style_cbar(cb, F)
    h = [Patch(facecolor=g["hot"], label="Hot spot"), Patch(facecolor=g["cold"], label="Cold spot"),
         Patch(facecolor=g["ns"], label="Not significant")]
    if domain == "aoi":
        h.append(Patch(facecolor=M["nodata_color"], label="No data"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=len(h))
    note = ("Getis-Ord Gi*, 2,000 m band, 90 m cells. " +
            ("Urban core: 1 km built-up density >= 50% on the 2025 map (D-36). " if domain == "urban" else "") +
            "Summer shares over 35 summers (no 2003, 2010).")
    fl.projection_note(fig, F, note)
    fl.save(fig, root, cfg, f"hotspot_maps_{domain}", written)


def main(root=ROOT, domain="urban"):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    draw_hotspots(root, cfg, gdf, written, domain)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
