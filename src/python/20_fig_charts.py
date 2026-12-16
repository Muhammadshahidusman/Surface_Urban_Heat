"""20_fig_charts.py: publication charts for Phases 2 and 4.

Writes to paths.figures (formats in figures.formats):
  land_change    Figure 4: (a) alluvial flow of the four classes 1989-2001-2013-2025 (T_transitions_<A>_<B>.csv,
                 temporally consistent maps; conversions in the colour of the new class); (b) built-up and
                 (c) vegetation area per epoch: corrected mapped area (line, T3_areas_tc.csv) and error-adjusted
                 area with 95% CI for the validated epochs (diamond and band, T3_areas.csv; Olofsson et al.
                 2014, D-29)
  suhi_series    Figure 6: surface urban heat island intensity (built-up minus stable-barren reference, D-31)
                 per summer: (a) Landsat day 1989-2025, reference as defined and elevation-matched (D-43,
                 T_suhi_reference_sensitivity.csv); (b) MODIS day and night 2003-2025 with the annual (latest)
                 maps; (c) MODIS night with the maps of suhi.figure_fixed_map_epochs fixed. Sen's slope lines from
                 T4_trends.csv and T4_trends_reference_sensitivity.csv (slope per decade; intercept = median(y - slope * year), Sen 1968); incomplete
                 and thin years (lst.incomplete_years, lst.thin_years) as hollow markers
Run:  python src/python/20_fig_charts.py [--root DIR]
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def sen_line(t, y, slope_per_decade):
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


def fig_land_change(root, cfg, written):
    """(a) alluvial flow of the four classes across the epochs (transition matrices, temporally consistent maps);
    (b) built-up and (c) vegetation area per epoch: mapped (line) and error-adjusted with 95% CI (2013, 2025)."""
    F, M = cfg["figures"], cfg["figures"]["maps"]
    c = F["colors"]
    td = root / cfg["paths"]["tables"]
    tc = pd.read_csv(td / "T3_areas_tc.csv")
    adj = pd.read_csv(td / "T3_areas.csv")
    years = cfg["lulc"]["epochs"]
    classes = ["built_up", "vegetation", "water", "barren"]          # top to bottom
    code = {"built_up": 1, "vegetation": 2, "barren": 3, "water": 4}
    col = {k: M["lulc_colors"][v] for k, v in code.items()}
    col["barren"] = c["from_barren"]                                  # the map cream is too pale for a chart
    mats = [pd.read_csv(td / f"T_transitions_{y0}_{y1}.csv", index_col=0).loc[classes, classes]
            for y0, y1 in zip(years[:-1], years[1:])]
    fig = plt.figure(figsize=(F["width_double_mm"] * fl.MM, 78 * fl.MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=0.55, wspace=0.22)
    ax = fig.add_subplot(gs[:, 0])
    total = mats[0].values.sum()
    gap = 0.018 * total
    nw = 0.07                                                         # node width (x units)

    def stack(vals):
        out, y = {}, 0.0
        for k in classes:
            out[k] = [y, y + vals[k]]
            y += vals[k] + gap
        return out

    nodes = [stack(mats[0].sum(axis=1))] + [stack(m.sum(axis=0)) for m in mats]
    for i, m in enumerate(mats):
        out_y = {k: nodes[i][k][0] for k in classes}
        in_y = {k: nodes[i + 1][k][0] for k in classes}
        for src in classes:
            for dst in classes:
                f = m.loc[src, dst]
                if f <= 0:
                    continue
                conv = src != dst
                ribbon(ax, i + nw / 2, i + 1 - nw / 2, out_y[src], out_y[src] + f, in_y[dst], in_y[dst] + f,
                       col[dst] if conv else col[src], 0.75 if conv else 0.28)
                out_y[src] += f
                in_y[dst] += f
    for i, nd in enumerate(nodes):
        for k in classes:
            y0, y1 = nd[k]
            ax.add_patch(plt.Rectangle((i - nw / 2, y0), nw, max(y1 - y0, 0), color=col[k], linewidth=0, zorder=3))
        ax.text(i, -0.04 * total, str(years[i]), ha="center", va="bottom", fontweight="bold", color=c["ink"])
    last = nodes[-1]
    for k in ["built_up", "vegetation", "barren"]:                  # water (< 3 km2) is too thin to label
        y0, y1 = last[k]
        ax.text(len(years) - 1 + nw / 2 + 0.06, (y0 + y1) / 2, M["lulc_labels"][code[k]], va="center",
                ha="left", color=c["ink"])
    ax.set_xlim(-0.1, len(years) - 0.55)
    ax.set_ylim(last["barren"][1] + 0.01 * total, -0.09 * total)
    ax.axis("off")
    ax.set_title("(a) Land-cover flows", loc="left", fontweight="bold")
    # (b), (c) area per epoch
    for k, (cls, cd) in enumerate([("built_up", 1), ("vegetation", 2)]):
        bx = fig.add_subplot(gs[k, 1])
        cc = M["lulc_colors"][cd]
        v = tc[tc.class_name == cls].set_index("year").loc[years, "mapped_km2_tc"]
        bx.fill_between(years, v.values, 0, color=cc, alpha=0.10, linewidth=0, zorder=1)
        bx.plot(years, v.values, color=cc, linewidth=1.5, marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3, label="Mapped")
        a = adj[(adj.class_name == cls) & adj.validated.astype(bool)]
        xa = a.year.to_numpy() + 1.6
        bx.vlines(xa, a.adjusted_km2 - a.adjusted_ci95_km2, a.adjusted_km2 + a.adjusted_ci95_km2, color=cc,
                  linewidth=3.2, alpha=0.35, zorder=2)
        bx.scatter(xa, a.adjusted_km2, marker="D", s=16, facecolor="white", edgecolor=cc, linewidth=1.1, zorder=4,
                   label="Error-adjusted, 95% CI")
        bx.set_xticks(years)
        bx.set_xlim(years[0] - 3, years[-1] + 4)
        bx.set_ylim(0, (a.adjusted_km2 + a.adjusted_ci95_km2).max() * 1.08)
        clean(bx, c, f"({chr(98 + k)}) {M['lulc_labels'][cd]} area (km²)")
        if k == 0:
            bx.legend(loc="upper left", borderaxespad=0, handletextpad=0.4)
    fl.save(fig, root, cfg, "land_change", written)


def fig_suhi(root, cfg, written):
    F = cfg["figures"]
    c = F["colors"]
    fs = F["font_size"] - 0.5
    td = root / cfg["paths"]["tables"]
    s = pd.read_csv(td / "T_suhi_series.csv")
    tr = pd.read_csv(td / "T4_trends.csv").set_index(["series", "variant"])
    flag = s.incomplete_year.astype(bool) | s.thin_year.astype(bool)
    fig, axes = plt.subplots(1, 3, figsize=(F["width_double_mm"] * fl.MM, 62 * fl.MM),
                             gridspec_kw=dict(width_ratios=[1.45, 1, 1], wspace=0.22))

    def series(ax, t, y, fl_, col, mk, slope_key, fill=False):
        t, y, fl_ = np.asarray(t, float), np.asarray(y, float), np.asarray(fl_, bool)
        ok = np.isfinite(y)
        if fill:
            ax.fill_between(t[ok], y[ok], 0, color=col, alpha=0.10, linewidth=0, zorder=1)
        ax.plot(t[ok], y[ok], color=col, linewidth=1.1, zorder=2)
        ax.scatter(t[ok & ~fl_], y[ok & ~fl_], s=11, marker=mk, color=col, edgecolor="white", linewidth=0.5,
                   zorder=3)
        ax.scatter(t[ok & fl_], y[ok & fl_], s=11, marker=mk, facecolor="white", edgecolor=col, linewidth=0.8,
                   zorder=3)
        r = slope_key if isinstance(slope_key, pd.Series) else tr.loc[slope_key]
        ax.plot(t[ok], sen_line(t[ok], y[ok], r.sen_slope_per_decade), color=col, linewidth=1.2,
                linestyle=(0, (4, 2)), zorder=4)
        sig = "" if r.p < 0.05 else " (n.s.)"
        return f"{r.sen_slope_per_decade:+.2f} °C per decade{sig}"

    def frame(ax, title):
        ax.axhline(0, color=c["axis"], linewidth=0.7, zorder=1)
        clean(ax, c, title)
        ax.set_xticks([1990, 2000, 2010, 2020] if ax is axes[0] else [2005, 2015, 2025])

    ax = axes[0]
    rs = cfg["suhi"]["reference_sensitivity"]
    va = f"elev_{rs['elevation_bin_m']}m"
    e = pd.read_csv(root / rs["series_table"])
    e = e[(e.sensor == "landsat_day") & (e.builtup_map.astype(str) == "latest") & (e.variant == va)].set_index("year")
    e = e.suhi_C.where(e.used_in_trend.astype(bool)).reindex(s.year)
    er = pd.read_csv(root / rs["trend_table"])
    er = er[(er.series == "landsat_day") & (er.builtup_map.astype(str) == "latest") & (er.reference == va)
            & (er.period == "base")].iloc[0]
    ha = []
    for y_, col, mk, lab, key in [(s.landsat_suhi_C_all, c["landsat"], "o", "As defined", ("landsat_suhi_all", "base")),
                                  (e.values, c["ink_secondary"], "s", "Elevation-matched", er)]:
        t_ = series(ax, s.year, y_, flag, col, mk, key)
        ha.append(Line2D([], [], color=col, marker=mk, markersize=3.5, markeredgecolor="white",
                         markeredgewidth=0.5, linewidth=1.1, label=f"{lab}, {t_}"))
    frame(ax, "(a) Landsat, day")
    ax.set_ylabel("SUHI intensity (°C)")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.24 * (hi_ - lo_))
    ax.legend(handles=ha, loc="upper left", borderaxespad=0, handlelength=2)
    m = s.year >= cfg["modis"]["years"][0]
    ax = axes[1]
    hb = []
    for key, col, mk, lab in [("night", c["night"], "s", "Night"), ("day", c["day"], "o", "Day")]:
        t_ = series(ax, s.year[m], s[f"modis_{key}_suhi_C"][m], flag[m], col, mk, (f"modis_{key}_suhi", "base"))
        hb.append(Line2D([], [], color=col, marker=mk, markersize=3.5, markeredgecolor="white",
                         markeredgewidth=0.5, linewidth=1.1, label=f"{lab}, {t_}"))
    frame(ax, "(b) MODIS, day and night")
    ax.legend(handles=hb, loc="center left", bbox_to_anchor=(0, 0.5), borderaxespad=0, handlelength=2)
    ax = axes[2]
    hc = []
    ramp = dict(zip(cfg["lulc"]["epochs"], c["epoch_ramp"]))
    for E, mk in zip(cfg["suhi"]["figure_fixed_map_epochs"], ["o", "s"]):
        col = ramp[E]
        f = pd.read_csv(td / f"T_suhi_series_fixed{E}.csv")
        mm = f.year >= cfg["modis"]["years"][0]
        ff = f.incomplete_year.astype(bool) | f.thin_year.astype(bool)
        t_ = series(ax, f.year[mm], f.modis_night_suhi_C[mm], ff[mm], col, mk, ("modis_night_suhi", f"fixed_map_{E}"))
        hc.append(Line2D([], [], color=col, marker=mk, markersize=3.5, markeredgecolor="white",
                         markeredgewidth=0.5, linewidth=1.1, label=f"{E} map, {t_}"))
    frame(ax, "(c) MODIS night, fixed maps")
    ax.legend(handles=hc, loc="lower left", borderaxespad=0, handlelength=2)
    lo = min(a.get_ylim()[0] for a in axes[1:])
    hi = max(a.get_ylim()[1] for a in axes[1:])
    for a in axes[1:]:
        a.set_ylim(lo, hi)
    axes[2].tick_params(labelleft=False)
    h = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=c["ink_secondary"],
                markersize=3.5, label="Incomplete or thin year"),
         Line2D([], [], color=c["ink_secondary"], linestyle=(0, (4, 2)), linewidth=1.2, label="Sen's slope")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, columnspacing=2, handlelength=2.6)
    fl.save(fig, root, cfg, "suhi_series", written)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    written = []
    fig_land_change(root, cfg, written)
    fig_suhi(root, cfg, written)
    for p in written:
        print(p.relative_to(root))


if __name__ == "__main__":
    main()
