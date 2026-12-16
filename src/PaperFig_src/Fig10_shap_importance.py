"""Fig10_shap_importance.py: Figure 10, share of mean |SHAP| (%) per predictor group and predictor (XGBoost).

(a) 100% stacked bars of the predictor-group shares; (b) bubble grid of the predictor shares (circle area
proportional to the share, colour = group). Columns: the four Landsat epochs, then MODIS day and night for
attribution.modis_epochs. The 95% confidence intervals are in T5_shap_importance.csv (not drawn).

Inputs (Data/tables/):  T5_shap_importance.csv (rows with model == "xgboost")
Output:                 Figures/shap_importance.pdf, Figures/shap_importance.png
Run:                    python Fig10_shap_importance.py
"""
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402,F401
from matplotlib.patches import Patch  # noqa: E402

MM, EPOCHS = fl.MM, fl.EPOCHS


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    F, at = cfg["figures"], cfg["attribution"]
    fl.shap_setup(F)
    written = []
    imp = pd.read_csv(root / cfg["paths"]["tables"] / "T5_shap_importance.csv")
    imp = imp[imp.model == "xgboost"]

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
    fl.save(fig, root, cfg, "shap_importance", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
