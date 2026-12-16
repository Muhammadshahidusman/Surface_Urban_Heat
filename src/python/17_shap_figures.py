"""17_shap_figures.py: publication charts of the SHAP attribution (tasks 5.4 and 5.5).

Reads (all written by 16_shap.py):
  outputs/tables/T5_shap_importance.csv   shares of mean |SHAP| with 95% block-bootstrap CI (XGBoost)
  outputs/tables/T_shap_change.csv        change in share between epochs and between day and night
  outputs/tables/T5_shap_dependence.csv   binned mean SHAP per predictor value
  outputs/tables/T5_shap_thresholds.csv   zero crossings with CI, robust and single-threshold flags
Writes to paths.figures, one file per format in figures.formats:
  shap_importance   share of mean |SHAP| (%): (a) 100% stacked bars of the predictor groups; (b) bubble grid
                    of the predictors (area = share); columns: four Landsat epochs, MODIS day / night 2013, 2025
                    (the 95% CIs are in T5_shap_importance.csv)
  shap_change       change in share (percentage points) with 95% CI: (a) Landsat 1989 to 2025;
                    (b, c) MODIS day to night, 2013 and 2025; grey bar = CI includes zero
  shap_dependence   mean SHAP against NDVI, vegetation fraction and built-up fraction, with the
                    robust single thresholds marked (point and 95% CI on the zero line)
All styling (colours, font, widths, labels) comes from config figures.*.

Run:  python src/python/17_shap_figures.py [--root DIR]
"""
import argparse
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402

MM = 1 / 25.4
EPOCHS = ["1989", "2001", "2013", "2025"]
GAP = 0.55                     # extra space between predictor rows and group rows


def setup(F):
    fl.setup(F)                       # shared modern style (figlib.py)
    plt.rcParams["svg.fonttype"] = "none"


def rows(groups):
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
    if show:
        for t, k in zip(ax.get_yticklabels(), pos):
            if k.startswith("group:"):
                t.set_fontweight("bold")
                t.set_color(c["ink"])
    ax.tick_params(axis="y", length=0, pad=4)


def save(fig, name, F, figdir, written):
    for fmt in F["formats"]:
        p = figdir / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        written.append(p)
    plt.close(fig)


def fig_importance(imp, keys, F, at, figdir, written):
    """(a) 100% stacked bars of the predictor-group shares, one column per dataset; (b) bubble grid of the
    predictor shares on the same columns (circle area proportional to the share, colour = group)."""
    c = F["colors"]
    gcol = c["groups"]
    groups = at["shap_groups"]
    cols = [(f"landsat90_{e}", e) for e in EPOCHS]
    cols += [(f"modis1km_{y}_{t}", t.capitalize()) for y in at["modis_epochs"] for t in ("day", "night")]
    xs = np.array([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])
    share = {ds: imp[imp.dataset == ds].set_index("feature").share * 100 for ds, _ in cols}
    fig = plt.figure(figsize=(F["width_double_mm"] * MM, 128 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.35], hspace=0.12, left=0.2, right=0.86, top=0.86, bottom=0.03)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    # (a) stacked group shares
    for x, (ds, _) in zip(xs, cols):
        y0 = 0.0
        for g in groups:
            v = share[ds][f"group:{g}"]
            ax.bar(x, v, bottom=y0, width=0.62, color=gcol[g], edgecolor="white", linewidth=0.8, zorder=2)
            if v >= 8:
                ax.text(x, y0 + v / 2, f"{v:.0f}", ha="center", va="center", color="white",
                        fontsize=F["font_size"] - 0.5, fontweight="bold")
            y0 += v
    ax.set_ylim(0, 101)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Share (%)")
    ax.set_title("(a) Predictor groups", loc="left", fontweight="bold", x=-0.27, pad=26)
    # (b) bubble grid
    pos, y, prev = {}, 0.0, None
    for g, members in groups.items():
        if prev is not None:
            y += 0.45
        for k in members:
            pos[k] = (y, g)
            y += 1.0
        prev = g
    smax, vmax = 330.0, 50.0                      # marker area (pt^2) at a share of vmax %
    for x, (ds, _) in zip(xs, cols):
        for k, (yy, g) in pos.items():
            v = share[ds][k]
            bx.scatter(x, yy, s=smax * v / vmax, color=gcol[g], edgecolor="white", linewidth=0.4, zorder=3)
    for k, (yy, g) in pos.items():
        bx.axhline(yy, color=c["grid"], linewidth=0.5, zorder=1)
    bx.set_yticks([v[0] for v in pos.values()])
    bx.set_yticklabels([F["predictor_labels"][k] for k in pos])
    bx.set_ylim(y - 0.4, -0.6)
    bx.set_title("(b) Predictors", loc="left", fontweight="bold", x=-0.27)
    for a_ in (ax, bx):
        a_.set_xlim(-0.6, xs[-1] + 0.6)
        a_.tick_params(length=0)
        a_.spines["bottom"].set_visible(False)
        a_.grid(False)
    ax.grid(axis="y", color=c["grid"], linewidth=0.5)
    ax.set_axisbelow(True)
    bx.set_xticks([])
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in cols])
    ax.xaxis.tick_top()
    bt = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    heads = [(0, 3, "Landsat, day")] + [(4.7 + 2 * i, 5.7 + 2 * i, f"MODIS {yv}") for i, yv in enumerate(at["modis_epochs"])]
    for x0, x1, t in heads:
        ax.plot([x0 - 0.35, x1 + 0.35], [1.2, 1.2], transform=bt, color=c["axis"], linewidth=0.6, clip_on=False)
        ax.text((x0 + x1) / 2, 1.23, t, transform=bt, ha="center", va="bottom", fontweight="bold", color=c["ink"])
    # legends on the right: groups, then bubble sizes
    hg = [Patch(color=gcol[g], label=F["group_labels"][g]) for g in groups]
    ax.legend(handles=hg[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0)
    hs = [plt.scatter([], [], s=smax * v / vmax, color=c["ink_secondary"], edgecolor="white", label=f"{v}%")
          for v in (5, 15, 30)]
    bx.legend(handles=hs, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, labelspacing=1.4,
              title="Share", alignment="left", handletextpad=0.8)
    save(fig, "shap_importance", F, figdir, written)


def fig_change(chg, keys, F, at, figdir, written):
    """Diverging bars of the change in share, with 95% CI; grey = CI includes zero."""
    c = F["colors"]
    pos = ypos(keys)
    first, last = f"landsat90_{EPOCHS[0]}", f"landsat90_{EPOCHS[-1]}"
    sets = [(f"(a) Landsat, {EPOCHS[0]} to {EPOCHS[-1]}",
             chg[(chg.comparison == "first_to_last_epoch") & (chg["from"] == first) & (chg["to"] == last)])]
    sets += [(f"({chr(98 + i)}) MODIS {y}, day to night",
              chg[(chg.comparison == "day_to_night") & (chg["from"] == f"modis1km_{y}_day")])
             for i, y in enumerate(at["modis_epochs"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(F["width_double_mm"] * MM, 92 * MM), sharey=True,
                             gridspec_kw=dict(width_ratios=[1] + [1.15] * (len(sets) - 1), wspace=0.12))
    for j, (ax, (title, d)) in enumerate(zip(axes, sets)):
        d = d.set_index("feature")
        for k, y in pos.items():
            if k not in d.index:
                continue
            r = d.loc[k]
            v, lo, hi = 100 * r.change, 100 * r.ci_low, 100 * r.ci_high
            sig = bool(r.ci_excludes_zero)
            col = (c["gain"] if v > 0 else c["loss"]) if sig else c["not_sig"]
            ax.barh(y, v, height=0.66, color=col, edgecolor="none", zorder=2)
            ax.plot([lo, hi], [y, y], color=c["ink"], linewidth=0.7, solid_capstyle="butt", zorder=3)
        ax.axvline(0, color=c["ink"], linewidth=0.7, zorder=4)
        gy = min(v for k, v in pos.items() if k.startswith("group:"))
        ax.axhline(gy - 0.5 - GAP / 2, color=c["axis"], linewidth=0.5, zorder=1)
        row_labels(ax, pos, F, show=(j == 0))
        ax.grid(axis="x", color=c["grid"], linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontweight="bold")
        lim = max(abs(np.array(ax.get_xlim())))
        ax.set_xlim(-lim, lim)
    lim = max(abs(np.array(ax.get_xlim()))[1] for ax in axes[1:])   # MODIS panels on one scale
    for ax in axes[1:]:
        ax.set_xlim(-lim, lim)
    axes[len(axes) // 2].set_xlabel("Change in share (percentage points)")
    h = [Patch(color=c["gain"], label="Larger share"), Patch(color=c["loss"], label="Smaller share"),
         Patch(color=c["not_sig"], label="95% CI includes 0"),
         Line2D([], [], color=c["ink"], linewidth=0.7, label="95% CI")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, columnspacing=1.6)
    save(fig, "shap_change", F, figdir, written)


def fig_dependence(dep, thr, F, at, figdir, written):
    c = F["colors"]
    preds = at["threshold_predictors"]
    fig, axes = plt.subplots(2, len(preds), figsize=(F["width_double_mm"] * MM, 112 * MM),
                             gridspec_kw=dict(hspace=0.62, wspace=0.22))
    row_sets = [("Landsat, day",
                 [(f"landsat90_{e}", dict(color=col, ls="-", label=e)) for e, col in zip(EPOCHS, c["epoch_ramp"])]),
                ("MODIS",
                 [(f"modis1km_{y}_{t}", dict(color=c[t], ls=(0, (4, 2)) if i == 0 else "-",
                                             label=f"{y} {t}"))
                  for i, y in enumerate(at["modis_epochs"]) for t in ("day", "night")])]
    for r, (rtitle, members) in enumerate(row_sets):
        for j, p in enumerate(preds):
            ax = axes[r, j]
            ax.axhline(0, color=c["axis"], linewidth=0.7, zorder=1)
            for ds, st in members:
                d = dep[(dep.dataset == ds) & (dep.feature == p)].sort_values("value")
                ax.plot(d.value, d.mean_shap, color=st["color"], linestyle=st["ls"], linewidth=1.5,
                        solid_capstyle="round", label=st["label"], zorder=2)
                t = thr[(thr.dataset == ds) & (thr.feature == p)]
                if len(t) and bool(t.single_threshold.iloc[0]) and bool(t.crossing_robust.iloc[0]):
                    t = t.iloc[0]
                    ax.plot([t.first_crossing_ci_low, t.first_crossing_ci_high], [0, 0], color=st["color"],
                            linewidth=3.2, alpha=0.45, solid_capstyle="round", zorder=3)
                    ax.scatter([t.first_crossing], [0], s=26, marker="o", facecolor=st["color"],
                               edgecolor="white", linewidth=0.9, zorder=4)
            ax.grid(axis="y", color=c["grid"], linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_title(f"({chr(97 + r * len(preds) + j)}) {F['predictor_labels'][p]}", loc="left",
                         fontweight="bold")
            if j == 0:
                ax.set_ylabel("SHAP value (°C)")
        # row header and its legend on one line above the row
        a0 = axes[r, 0].get_position()
        fig.text(a0.x0, a0.y1 + 0.072, rtitle, fontweight="bold", fontsize=F["font_size"] + 1,
                 color=c["ink"], va="bottom")
        h, l = axes[r, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower right", bbox_to_anchor=(axes[r, -1].get_position().x1, a0.y1 + 0.058),
                   ncol=len(h), handlelength=2.2, columnspacing=1.4, borderaxespad=0)
    save(fig, "shap_dependence", F, figdir, written)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    cfg = yaml.safe_load(open(root / "src/config.yaml", encoding="utf-8"))
    F, at = cfg["figures"], cfg["attribution"]
    tdir, figdir = root / cfg["paths"]["tables"], root / cfg["paths"]["figures"]
    figdir.mkdir(parents=True, exist_ok=True)
    setup(F)
    written = []
    keys = rows(at["shap_groups"])

    imp = pd.read_csv(tdir / "T5_shap_importance.csv")
    imp = imp[imp.model == "xgboost"]
    chg = pd.read_csv(tdir / "T_shap_change.csv")
    dep = pd.read_csv(tdir / "T5_shap_dependence.csv")
    thr = pd.read_csv(tdir / "T5_shap_thresholds.csv")

    fig_importance(imp, keys, F, at, figdir, written)
    fig_change(chg, keys, F, at, figdir, written)
    fig_dependence(dep, thr, F, at, figdir, written)

    for p in written:
        print(p.relative_to(root))


if __name__ == "__main__":
    main()
