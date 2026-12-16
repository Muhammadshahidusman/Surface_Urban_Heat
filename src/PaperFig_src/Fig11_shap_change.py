"""Fig11_shap_change.py: Figure 11, change in the share of mean |SHAP| (percentage points) with 95% CI.

(a) Landsat, first to last epoch (1989 to 2025); (b, c) MODIS day to night for each of attribution.modis_epochs.
Diverging bars: larger share in figures.colors.gain, smaller in loss; grey bar = the 95% CI includes zero.
Predictors are grouped as in attribution.shap_groups, followed by the group totals.

Inputs (Data/tables/):  T_shap_change.csv
Output:                 Figures/shap_change.pdf, Figures/shap_change.png
Run:                    python Fig11_shap_change.py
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
from matplotlib.patches import Patch  # noqa: E402

MM, EPOCHS, GAP = fl.MM, fl.EPOCHS, fl.GAP


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    F, at = cfg["figures"], cfg["attribution"]
    fl.shap_setup(F)
    written = []
    chg = pd.read_csv(root / cfg["paths"]["tables"] / "T_shap_change.csv")
    keys = fl.shap_rows(at["shap_groups"])

    c = F["colors"]
    pos = fl.ypos(keys)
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
        fl.row_labels(ax, pos, F, show=(j == 0))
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
    fl.save(fig, root, cfg, "shap_change", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
