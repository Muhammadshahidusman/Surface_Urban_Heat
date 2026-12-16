"""19_fig_maps.py: publication map figures for Phases 2 to 4.

Writes to paths.figures (formats in figures.formats):
  lulc_maps            Figure 3: corrected land-cover maps (lulc.analysis_map) for the four epochs, exact titles (D-16)
  lst_maps             Figure 5: summer LST (figures.maps.lst_band) of the four epoch years, identical classes
  lst_trend_maps       Figure 6: per-pixel Sen's slope per decade, relative (lead, D-35) and absolute; pixels
                       without a significant trend (|z| <= 1.96) in light grey
  thermal_zone_maps    Figure 8: thermal zones (D-33) of the four epoch years
  hotspot_maps_urban   Figure 9: Gi* hot / cold spots in the urban core (D-36) per epoch, and persistence
                       (epochs hot or cold, share of summers hot or cold)
  hotspot_maps_aoi     Supplementary Figure S1: the same for the whole AOI (locked run)
Inputs: data/processed/lulc_<TAG>_tc.tif, data/interim/LST_Landsat/lst_summer_<YEAR>.tif,
data/processed/zones/zones_<YEAR>.tif, outputs/maps/lst_sen_slope_<variant>.tif, gi[_urban]_<YEAR>.tif,
hotspot_frequency[_annual][_urban].tif, hotspot_urban_domain.tif, the AOI boundary.
Cartography: classes defined in config and identical across panels of a figure; outside the AOI white; inside
the AOI without a value dark grey (figures.maps.nodata_color); EPSG:32638, north up, scale bar.

Run:  python src/python/19_fig_maps.py [--root DIR] [--only NAME ...]
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def epoch_tags(cfg):
    return [(y, f"E{i + 1}_{y}") for i, y in enumerate(cfg["lulc"]["epochs"])]


def grid(F, nrow, ncol, aspect, width_mm=None, extra_h=0.6, wspace=0.03, hspace=0.12, title_in=0.22):
    """Panels sized to the map aspect so no white space is left between rows; extra_h (inches) is kept
    free at the bottom for legends and notes, title_in above each row for panel titles."""
    w = (width_mm or F["width_double_mm"]) * fl.MM
    pw = w * 0.99 / (ncol + wspace * (ncol - 1))
    ph = pw * aspect
    H = nrow * (ph + title_in) + extra_h
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, H), squeeze=False,
                             gridspec_kw=dict(left=0.005, right=0.995, top=1 - title_in / H,
                                              bottom=extra_h / H, wspace=wspace, hspace=title_in / ph))
    return fig, axes


def draw_nodata(ax, inside, valid, ext, color):
    m = inside & ~valid
    ax.imshow(np.where(m, 1.0, np.nan), extent=ext, cmap=ListedColormap([color]), vmin=0, vmax=1,
              interpolation="nearest")


def classed_cmap(name, n, lo=0.0, hi=1.0):
    cm = ListedColormap(plt.get_cmap(name)(np.linspace(lo, hi, n)))
    cm.set_bad((0, 0, 0, 0))
    return cm


def finish_map(ax, gdf, F, ext, i, title=None, bar_km=None, corner="lower left"):
    fl.outline(ax, gdf, F)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    fl.map_axes(ax)
    fl.panel_title(ax, i, title)
    if bar_km:
        fl.scale_bar(ax, ext, bar_km, F, corner=corner)


def fig_lulc(root, cfg, gdf, written):
    F, M = cfg["figures"], cfg["figures"]["maps"]
    codes = sorted(M["lulc_colors"])
    cm = ListedColormap([M["lulc_colors"][k] for k in codes])
    cm.set_bad((0, 0, 0, 0))
    fig, axes = grid(F, 2, 2, 3149 / 4552, extra_h=0.45)
    for i, (y, tag) in enumerate(epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["lulc"]["analysis_map"].format(tag=tag))
        inside = fl.inside_mask(gdf, a.shape, tr)
        ax = axes.flat[i]
        draw_nodata(ax, inside, np.isin(a, codes), ext, M["nodata_color"])
        a[~np.isin(a, codes)] = np.nan
        ax.imshow(a, extent=ext, cmap=cm, vmin=codes[0] - 0.5, vmax=codes[-1] + 0.5, interpolation="nearest")
        finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                   M["scale_bar_km"]["aoi"] if i == 2 else None)
    h = [Patch(facecolor=M["lulc_colors"][k], edgecolor=F["colors"]["ink_secondary"], linewidth=0.3,
               label=M["lulc_labels"][k]) for k in codes]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=len(h), handlelength=1.4)
    fl.projection_note(fig, F, "Temporally consistent maps (built-up never reverts to barren).")
    fl.save(fig, root, cfg, "lulc_maps", written)


def colorbar_below(fig, cm, norm, edges, label, fmt, F, y=0.05):
    cax = fig.add_axes([0.25, y, 0.5, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cm, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=edges, extend="both", extendfrac=0.06)
    cb.ax.set_xticklabels([fmt(t) for t in edges])
    fl.style_cbar(cb, F, label)


def fig_lst(root, cfg, gdf, written):
    F, M = cfg["figures"], cfg["figures"]["maps"]
    e = np.array(M["lst_breaks_C"], float)
    n = len(e) + 1
    cm = classed_cmap(M["lst_cmap"], n, 0.05, 1.0)
    cm.set_under(cm(0))
    cm.set_over(cm(n - 1))
    norm = BoundaryNorm(e, n, extend="both")
    fig, axes = grid(F, 2, 2, 3149 / 4552, extra_h=0.8)
    for i, (y, tag) in enumerate(epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["lst"]["landsat_dir"] / f"lst_summer_{y}.tif", M["lst_band"])
        inside = fl.inside_mask(gdf, a.shape, tr)
        ax = axes.flat[i]
        draw_nodata(ax, inside, np.isfinite(a), ext, M["nodata_color"])
        a[~inside] = np.nan
        ax.imshow(np.ma.masked_invalid(a), extent=ext, cmap=cm, norm=norm, interpolation="nearest")
        finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                   M["scale_bar_km"]["aoi"] if i == 2 else None)
    colorbar_below(fig, cm, norm, e, "Summer LST (°C)", lambda t: f"{t:.0f}", F, y=0.07)
    fig.legend(handles=[Patch(facecolor=M["nodata_color"], label="No data")],
               loc="upper left", bbox_to_anchor=(0.01, 0.075))
    fl.projection_note(fig, F, "June to August median; single-channel LST with ASTER GED emissivity.")
    fl.save(fig, root, cfg, "lst_maps", written)


def fig_trend(root, cfg, gdf, written):
    F, M = cfg["figures"], cfg["figures"]["maps"]
    fig, axes = grid(F, 1, 2, 3149 / 4552, extra_h=1.0, wspace=0.06)
    titles = {"relative": "Relative to study-area mean", "absolute": "Absolute"}
    for i, var in enumerate(M["trend_variants"]):
        p = root / cfg["paths"]["maps"] / cfg["pixel_trend"]["out_name"].format(variant=var)
        s, tr, ext = fl.read(p, "sen_slope_C_per_decade")
        sig, _, _ = fl.read(p, "sig")
        inside = fl.inside_mask(gdf, s.shape, tr)
        e = np.array(M[f"trend_{var}_breaks"], float)
        n = len(e) + 1
        if var == "relative":
            cm = classed_cmap("RdBu_r", n, 0.05, 0.95)
        else:
            cm = classed_cmap(M["lst_cmap"], n, 0.1, 1.0)
        cm.set_under(cm(0))
        cm.set_over(cm(n - 1))
        norm = BoundaryNorm(e, n, extend="both")
        ax = axes[0, i]
        draw_nodata(ax, inside, np.isfinite(s), ext, M["nodata_color"])
        ns = inside & np.isfinite(s) & (sig == 0)
        ax.imshow(np.where(ns, 1.0, np.nan), extent=ext, cmap=ListedColormap([M["nonsig_color"]]), vmin=0, vmax=1,
                  interpolation="nearest")
        v = np.where(inside & np.isfinite(s) & (sig != 0), s, np.nan)
        ax.imshow(np.ma.masked_invalid(v), extent=ext, cmap=cm, norm=norm, interpolation="nearest")
        finish_map(ax, gdf, F, ext, i, titles.get(var, var), M["scale_bar_km"]["aoi"] if i == 0 else None)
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


def fig_zones(root, cfg, gdf, written):
    F, M = cfg["figures"], cfg["figures"]["maps"]
    labels = M["zone_labels"]
    cols = plt.get_cmap(M["zone_cmap"])(np.linspace(0.05, 0.95, len(labels)))
    cm = ListedColormap(cols)
    cm.set_bad((0, 0, 0, 0))
    fig, axes = grid(F, 2, 2, 3149 / 4552, extra_h=0.55)
    for i, (y, tag) in enumerate(epoch_tags(cfg)):
        a, tr, ext = fl.read(root / cfg["thermal_zones"]["zone_dir"] / f"zones_{y}.tif")
        inside = fl.inside_mask(gdf, a.shape, tr)
        ok = np.isfinite(a) & (a >= 1)
        ax = axes.flat[i]
        draw_nodata(ax, inside, ok, ext, M["nodata_color"])
        a[~(ok & inside)] = np.nan
        ax.imshow(a, extent=ext, cmap=cm, vmin=0.5, vmax=len(labels) + 0.5, interpolation="nearest")
        finish_map(ax, gdf, F, ext, i, str(y),  # D-42: year only; epoch titles in the caption
                   M["scale_bar_km"]["aoi"] if i == 2 else None)
    h = [Patch(facecolor=cols[k], label=labels[k]) for k in range(len(labels))]
    h.append(Patch(facecolor=M["nodata_color"], label="No data"))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.07), ncol=4)
    fl.projection_note(fig, F, "Zones of the normalised index z = (LST - summer mean) / summer standard deviation.")
    fl.save(fig, root, cfg, "thermal_zone_maps", written)


def fig_hotspots(root, cfg, gdf, written, domain):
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
    fig, axes = grid(F, 2, 4, asp, extra_h=0.75)
    edge = gdf
    if domain == "urban":                    # outline the urban core instead of AOI fragments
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
            draw_nodata(ax, inside, np.isfinite(a), ext, M["nodata_color"])
        ax.imshow(a, extent=ext, cmap=cm, vmin=-1.5, vmax=1.5, interpolation="nearest")
        finish_map(ax, edge, F, view, i, str(y), bar if i == 0 else None,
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
        cmj = classed_cmap(cmn, n, 0.08, 1.0)
        ax.imshow(np.ma.masked_invalid(v), extent=ext, cmap=cmj, norm=BoundaryNorm(e, n), interpolation="nearest")
        finish_map(ax, edge, F, view, 4 + j, lab)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    gdf = fl.aoi(root, cfg)
    written = []
    jobs = {"lulc_maps": lambda: fig_lulc(root, cfg, gdf, written),
            "lst_maps": lambda: fig_lst(root, cfg, gdf, written),
            "lst_trend_maps": lambda: fig_trend(root, cfg, gdf, written),
            "thermal_zone_maps": lambda: fig_zones(root, cfg, gdf, written),
            "hotspot_maps_urban": lambda: fig_hotspots(root, cfg, gdf, written, "urban"),
            "hotspot_maps_aoi": lambda: fig_hotspots(root, cfg, gdf, written, "aoi")}
    for k, f in jobs.items():
        if not a.only or k in a.only:
            f()
            print(k, "done")
    for p in written:
        print(p.relative_to(root))


if __name__ == "__main__":
    main()
