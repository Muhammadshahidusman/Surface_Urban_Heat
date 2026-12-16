"""21_fig_study_area.py: Figure 1, location of the study area.

Writes to paths.figures (formats in figures.formats):
  study_area   (a) locator: Saudi Arabia and its neighbours (Natural Earth 1:10m admin-0 v5.1.1), the 13 Saudi
               regions (simplemaps.com, CC BY 4.0) with Riyadh Region shaded darker, seas, graticule, north arrow,
               scale bar, the study-area boundary (filled) and a box around it; Lambert azimuthal equal-area (figures.study_area.locator.crs).
               (b) study area in EPSG:32638: Copernicus GLO-30 elevation (six tiles mosaicked, resampled bilinearly
               to a dem_res_m grid) in earth tones blended with a hillshade, the 2025 urban core
               (paths.maps/hotspot_urban_domain.tif), the stable-barren SUHI reference zone (suhi.reference_zone_map,
               D-31), OSM major roads (attribution.osm_file), the city centre (attribution.city_centre_lonlat) and
               the study-area boundary; dashed graticule labelled in degrees and minutes, framed legend, elevation
               colour bar, scale bar and north arrow. Red zoom lines join the box in (a) to panel (b).
Layout and colours: config figures.study_area.
Run:  python src/python/21_fig_study_area.py [--root DIR]
"""
import argparse
import pathlib
import sys

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import shape

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch, Patch  # noqa: E402


def polygons(path, crs):
    with rasterio.open(path) as r:
        a = r.read(1)
        m = np.nan_to_num(a) > 0
        geoms = [shape(g) for g, v in features.shapes(m.astype(np.uint8), mask=m, transform=r.transform)]
    return gpd.GeoDataFrame(geometry=geoms, crs=crs)


def deg_label(v, axis, minutes):
    hemi = ("E" if v >= 0 else "W") if axis == "x" else ("N" if v >= 0 else "S")
    v = abs(v)
    if not minutes:
        return f"{v:.0f}°{hemi}"
    d = int(np.floor(v + 1e-9))
    m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m:02d}′{hemi}"


def graticule(ax, ext, crs, step, S, minutes, zorder):
    """Dashed meridians and parallels in a projected CRS; labels where they meet the bottom and left frame."""
    to_g = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    to_p = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    n = 400
    xs, ys = np.linspace(ext[0], ext[1], n), np.linspace(ext[2], ext[3], n)
    lo, la = to_g.transform(np.r_[xs, xs, np.full(n, ext[0]), np.full(n, ext[1])],
                            np.r_[np.full(n, ext[2]), np.full(n, ext[3]), ys, ys])
    lons = np.arange(np.ceil(lo.min() / step) * step, lo.max() + 1e-9, step)
    lats = np.arange(np.ceil(la.min() / step) * step, la.max() + 1e-9, step)
    lat_d = np.linspace(la.min() - step, la.max() + step, 600)
    lon_d = np.linspace(lo.min() - step, lo.max() + step, 600)
    style = dict(color=S["graticule_color"], linewidth=0.4, linestyle=(0, (4, 3)), zorder=zorder)
    xt, xl, yt, yl = [], [], [], []
    for v in lons:
        x, y = to_p.transform(np.full_like(lat_d, v), lat_d)
        ax.plot(x, y, **style)
        xb = np.interp(ext[2], y, x)
        if ext[0] < xb < ext[1]:
            xt.append(xb)
            xl.append(deg_label(v, "x", minutes))
    for v in lats:
        x, y = to_p.transform(lon_d, np.full_like(lon_d, v))
        ax.plot(x, y, **style)
        yb = np.interp(ext[0], x, y)
        if ext[2] < yb < ext[3]:
            yt.append(yb)
            yl.append(deg_label(v, "y", minutes))
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, rotation=90, va="center")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])


def frame(ax, S, F):
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(S["frame_color"])
        s.set_linewidth(0.7)
    ax.tick_params(length=2.5, width=0.5, direction="out", color=S["frame_color"], pad=2,
                   labelsize=F["font_size"] - 0.5, labelcolor=F["colors"]["ink"])


def scale_bar(ax, x0, y0, km, ext, F):
    """Alternating black / white bar with 0, half and full length above it and the unit to the right."""
    ink = F["colors"]["ink"]
    L = km * 1000
    W, H = ext[1] - ext[0], ext[3] - ext[2]
    h = 0.014 * H
    for k in range(4):
        ax.add_patch(plt.Rectangle((x0 + k * L / 4, y0), L / 4, h, facecolor=ink if k % 2 == 0 else "white",
                                   edgecolor=ink, linewidth=0.4, zorder=12))
    fs = F["font_size"] - 1
    for v, x in ((0, x0), (km / 2, x0 + L / 2), (km, x0 + L)):
        ax.text(x, y0 + h + 0.012 * H, f"{v:g}", ha="center", va="bottom", fontsize=fs, color=ink, zorder=12)
    ax.text(x0 + L + 0.015 * W, y0 + h / 2, "km", ha="left", va="center", fontsize=fs, color=ink, zorder=12)


def locator(ax, root, cfg, aoi_ll, gdf):
    """(a) Saudi Arabia, its regions and neighbours; returns the projected study-area box corners."""
    F, S = cfg["figures"], cfg["figures"]["study_area"]
    L = S["locator"]
    crs = L["crs"]
    lo0, lo1, la0, la1 = L["lonlat_box"]
    to_p = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    t = np.linspace(0, 1, 100)
    gx, gy = to_p.transform(np.r_[lo0 + (lo1 - lo0) * t, np.full(100, lo1), lo1 - (lo1 - lo0) * t, np.full(100, lo0)],
                            np.r_[np.full(100, la0), la0 + (la1 - la0) * t, np.full(100, la1), la1 - (la1 - la0) * t])
    ext = [gx.min(), gx.max(), gy.min(), gy.max()]
    world = gpd.read_file(root / L["countries_shp"]).cx[lo0 - 10:lo1 + 10, la0 - 10:la1 + 10].to_crs(crs)
    sau = world[world.ADM0_A3 == L["country_a3"]]
    reg = gpd.clip(gpd.read_file(root / L["regions_shp"]).to_crs(crs), sau)
    ax.set_facecolor(L["sea_color"])
    world.plot(ax=ax, color=L["land_color"], edgecolor=L["border_color"], linewidth=0.3, zorder=1)
    sau.plot(ax=ax, color=L["country_color"], edgecolor="none", zorder=2)
    reg[reg["name"] == L["region_name"]].plot(ax=ax, color=L["region_color"], edgecolor="none", zorder=3)
    reg.boundary.plot(ax=ax, color=L["region_line"], linewidth=0.3, zorder=4)
    sau.boundary.plot(ax=ax, color=S["frame_color"], linewidth=0.7, zorder=5)
    graticule(ax, ext, crs, L["graticule_deg"], S, False, zorder=6)
    ink, fs = F["colors"]["ink"], F["font_size"]
    for text, lon, lat, rot, kind in L["labels"]:
        x, y = to_p.transform(lon, lat)
        kw = dict(main=dict(fontsize=fs, fontweight="bold", color=ink),
                  country=dict(fontsize=fs - 1, color=F["colors"]["ink_secondary"]),
                  sea=dict(fontsize=fs - 0.5, style="italic", color=L["sea_text"]))[kind]
        ax.text(x, y, text, rotation=rot, ha="center", va="center", zorder=8, **kw)
    gdf.to_crs(crs).plot(ax=ax, color=L["aoi_color"], edgecolor=L["aoi_color"], linewidth=0.3, zorder=9)
    pd_ = L["box_pad_deg"]                  # box a little larger than the study area so its outline shows
    a0, b0, a1, b1 = aoi_ll[0] - pd_, aoi_ll[1] - pd_, aoi_ll[2] + pd_, aoi_ll[3] + pd_
    bx, by = to_p.transform(np.r_[a0 + (a1 - a0) * t, np.full(100, a1), a1 - (a1 - a0) * t, np.full(100, a0)],
                            np.r_[np.full(100, b0), b0 + (b1 - b0) * t, np.full(100, b1), b1 - (b1 - b0) * t])
    ax.plot(bx, by, color=S["box_color"], linewidth=0.9, zorder=10)
    W, H = ext[1] - ext[0], ext[3] - ext[2]
    fl.north_arrow(ax, ext[0] + 0.07 * W, ext[3] - 0.22 * H, 0.11 * H, F)   # top left, clear of the zoom lines
    km = L["scale_bar_km"]
    scale_bar(ax, ext[0] + 0.05 * W, ext[2] + 0.05 * H, km, ext, F)        # lower left, clear of the zoom lines
    frame(ax, S, F)
    return dict(top=to_p.transform(a1, b1), bottom=to_p.transform(a1, b0))


def view_extent(gdf, S):
    """Frame of panel (b): study-area bounds plus a margin, wider on the right for the legend."""
    x0, y0, x1, y1 = gdf.total_bounds
    pad = S["margin_frac"] * max(x1 - x0, y1 - y0)
    return [x0 - pad, x1 + pad + S["extra_right_frac"] * (x1 - x0), y0 - pad, y1 + pad]


def study_area(ax, root, cfg, gdf):
    """(b) shaded elevation with the urban core, reference zone, roads, centre and boundary."""
    F, S = cfg["figures"], cfg["figures"]["study_area"]
    wcrs, gcrs = cfg["crs"]["working"], cfg["crs"]["geographic"]
    x0, y0, x1, y1 = gdf.total_bounds
    ext = view_extent(gdf, S)
    res = S["dem_res_m"]
    nc, nr = int(np.ceil((ext[1] - ext[0]) / res)), int(np.ceil((ext[3] - ext[2]) / res))
    tr = from_origin(ext[0], ext[3], res, res)
    gext = [ext[0], ext[0] + nc * res, ext[3] - nr * res, ext[3]]

    tiles = [root / cfg["attribution"]["dem_dir"] / f"Copernicus_DSM_COG_10_{t}_DEM.tif"
             for t in cfg["attribution"]["dem_tiles"]]
    srcs = [rasterio.open(p) for p in tiles]
    mos, mtr = merge(srcs)
    dcrs = srcs[0].crs
    for s in srcs:
        s.close()
    dem = np.full((nr, nc), np.nan, dtype="float32")
    reproject(mos[0].astype("float32"), dem, src_transform=mtr, src_crs=dcrs, dst_transform=tr, dst_crs=wcrs,
              resampling=Resampling.bilinear, dst_nodata=np.nan)
    inside = fl.inside_mask(gdf, dem.shape, tr)
    vmin, vmax = np.nanmin(dem[inside]), np.nanmax(dem[inside])
    cmap = LinearSegmentedColormap.from_list("elev", S["dem_colors"])
    hs = S["hillshade"]
    rgba = LightSource(azdeg=hs["azimuth"], altdeg=hs["altitude"]).shade(
        np.nan_to_num(dem, nan=float(np.nanmean(dem))), cmap=cmap, norm=Normalize(vmin, vmax), blend_mode="soft",
        vert_exag=hs["vert_exag"], dx=res, dy=res)
    rgba[..., 3] = inside & np.isfinite(dem)
    ax.imshow(rgba, extent=gext, interpolation="bilinear", zorder=1)
    graticule(ax, ext, wcrs, S["graticule_deg"], S, True, zorder=2)

    roads = gpd.clip(gpd.read_file(root / cfg["attribution"]["osm_file"]).to_crs(wcrs), gdf)
    core = polygons(root / cfg["paths"]["maps"] / "hotspot_urban_domain.tif", wcrs)
    ref = polygons(root / cfg["suhi"]["reference_zone_map"], wcrs)
    cx, cy = Transformer.from_crs(gcrs, wcrs, always_xy=True).transform(*cfg["attribution"]["city_centre_lonlat"])
    plt.rcParams["hatch.linewidth"] = 0.35
    ref.plot(ax=ax, facecolor="none", edgecolor=S["reference_color"], hatch=S["reference_hatch"], linewidth=0.35,
             zorder=3)
    roads.plot(ax=ax, color=S["road_color"], linewidth=0.3, zorder=4)
    core.boundary.plot(ax=ax, color=S["core_color"], linewidth=1.0, zorder=5)
    gdf.boundary.plot(ax=ax, color=S["frame_color"], linewidth=S["boundary_lw"], zorder=6)
    star = dict(marker="*", markersize=9, color=S["centre_color"], markeredgecolor=F["colors"]["ink"],
                markeredgewidth=0.6, linestyle="none")
    ax.plot(cx, cy, zorder=7, **star)

    h = [Line2D([], [], color=S["frame_color"], lw=S["boundary_lw"], label="Study area"),
         Line2D([], [], color=S["core_color"], lw=1.0, label="Urban core (2025)"),
         Patch(facecolor="white", edgecolor=S["reference_color"], hatch=S["reference_hatch"][:4], lw=0.35,
               label="Reference zone"),
         Line2D([], [], color=S["road_color"], lw=0.8, label="Major roads"),
         Line2D([], [], label="City centre", **{**star, "markersize": 7})]
    leg = ax.legend(handles=h, loc="lower right", frameon=True, fancybox=False, framealpha=1, borderpad=0.6,
                    edgecolor=S["frame_color"], handlelength=1.6, fontsize=F["font_size"] - 0.5)
    leg.get_frame().set_linewidth(0.6)
    leg.set_zorder(13)

    cax = ax.inset_axes(S["cbar_box"])
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin, vmax)), cax=cax, orientation="horizontal",
                      ticks=np.arange(np.ceil(vmin / 200) * 200, vmax, 200))
    fl.style_cbar(cb, F, "Elevation (m)")
    cb.ax.tick_params(labelcolor=F["colors"]["ink"])

    W, H = ext[1] - ext[0], ext[3] - ext[2]
    km = S["scale_bar_km"]
    fl.north_arrow(ax, ext[0] + 0.035 * W, ext[3] - 0.15 * H, 0.10 * H, F)
    scale_bar(ax, ext[0] + 0.08 * W, ext[3] - 0.10 * H, km, ext, F)
    frame(ax, S, F)
    ax.yaxis.tick_right()                 # latitude labels on the right: the zoom lines arrive on the left
    return ext, (float(vmin), float(vmax))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    root = pathlib.Path(ap.parse_args().root)
    cfg = fl.load_cfg(root)
    F, S = cfg["figures"], cfg["figures"]["study_area"]
    fl.setup(F)
    gdf = fl.aoi(root, cfg)
    a0, b0, a1, b1 = gdf.to_crs(cfg["crs"]["geographic"]).total_bounds

    # layout (inches): (a) and (b) side by side, (a) centred vertically on (b)
    W = F["width_double_mm"] * fl.MM
    left, right, bottom, top = 0.34, 0.36, 0.30, 0.24
    wa = S["width_ratio_a"] * W
    wb = W - left - wa - S["gap_in"] - right
    e = view_extent(gdf, S)
    hb = wb * (e[3] - e[2]) / (e[1] - e[0])
    L = S["locator"]
    to_p = Transformer.from_crs("EPSG:4326", L["crs"], always_xy=True)
    lo0, lo1, la0, la1 = L["lonlat_box"]
    t = np.linspace(0, 1, 100)
    gx, gy = to_p.transform(np.r_[lo0 + (lo1 - lo0) * t, np.full(100, lo1), lo1 - (lo1 - lo0) * t, np.full(100, lo0)],
                            np.r_[np.full(100, la0), la0 + (la1 - la0) * t, np.full(100, la1), la1 - (la1 - la0) * t])
    ha = wa * (gy.max() - gy.min()) / (gx.max() - gx.min())
    H = max(ha, hb) + bottom + top
    fig = plt.figure(figsize=(W, H))
    axb = fig.add_axes([(left + wa + S["gap_in"]) / W, bottom / H, wb / W, hb / H])
    axa = fig.add_axes([left / W, (bottom + (hb - ha) / 2) / H, wa / W, ha / H])

    corners = locator(axa, root, cfg, (a0, b0, a1, b1), gdf)
    ext, (vmin, vmax) = study_area(axb, root, cfg, gdf)
    axa.set_aspect("equal")
    axb.set_aspect("equal")
    fl.panel_title(axa, 0)
    fl.panel_title(axb, 1)
    for k, corner in (("top", (0, 1)), ("bottom", (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=corners[k], coordsA=axa.transData, xyB=corner, coordsB=axb.transAxes,
                                       color=S["box_color"], linewidth=0.7, zorder=20))
    fl.projection_note(fig, F, "(a) Lambert azimuthal equal-area; Natural Earth 1:10m countries, simplemaps.com "
                       "regions. (b) WGS 84 / UTM zone 38N; Copernicus GLO-30 elevation.")
    written = []
    fl.save(fig, root, cfg, "study_area", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    print(f"elevation inside the study area: {vmin:.0f} to {vmax:.0f} m")


if __name__ == "__main__":
    main()
