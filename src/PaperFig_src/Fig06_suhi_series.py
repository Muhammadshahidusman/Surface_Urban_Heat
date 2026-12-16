"""Fig06_suhi_series.py: Figure 6, surface urban heat island (SUHI) intensity per summer.

SUHI = built-up minus stable-barren reference (D-31). (a) Landsat day 1989 to 2025, reference as defined and
elevation-matched (D-43); (b) MODIS day and night 2003 to 2025 with the annual (latest) maps; (c) MODIS night
with the land-cover maps of suhi.figure_fixed_map_epochs held fixed. Dashed lines: Sen's slope (slope per decade
from the trend tables; intercept = median(y - slope * year), Sen 1968). Incomplete and thin years are hollow.

Inputs (Data/tables/):  T_suhi_series.csv, T4_trends.csv, T_suhi_reference_sensitivity.csv,
                        T4_trends_reference_sensitivity.csv, T_suhi_series_fixed2001.csv, T_suhi_series_fixed2025.csv
Output:                 Figures/suhi_series.pdf, Figures/suhi_series.png
Run:                    python Fig06_suhi_series.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    written = []
    F = cfg["figures"]
    c = F["colors"]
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
        ax.plot(t[ok], fl.sen_line(t[ok], y[ok], r.sen_slope_per_decade), color=col, linewidth=1.2,
                linestyle=(0, (4, 2)), zorder=4)
        sig = "" if r.p < 0.05 else " (n.s.)"
        return f"{r.sen_slope_per_decade:+.2f} °C per decade{sig}"

    def frame(ax, title):
        ax.axhline(0, color=c["axis"], linewidth=0.7, zorder=1)
        fl.clean(ax, c, title)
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
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
