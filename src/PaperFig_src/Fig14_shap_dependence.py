"""Fig14_shap_dependence.py: Figure 14, SHAP dependence and thresholds (XGBoost).

Mean SHAP (binned) against each predictor in attribution.threshold_predictors (NDVI, vegetation fraction,
built-up fraction). Top row: Landsat day, one line per epoch; bottom row: MODIS day and night for
attribution.modis_epochs. A threshold is marked (point and 95% CI on the zero line) only where it is a single,
robust zero crossing.

Inputs (Data/tables/):  T5_shap_dependence.csv, T5_shap_thresholds.csv
Output:                 Figures/shap_dependence.pdf, Figures/shap_dependence.png
Run:                    python Fig14_shap_dependence.py
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MM, EPOCHS = fl.MM, fl.EPOCHS


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    F, at = cfg["figures"], cfg["attribution"]
    fl.shap_setup(F)
    written = []
    tdir = root / cfg["paths"]["tables"]
    dep = pd.read_csv(tdir / "T5_shap_dependence.csv")
    thr = pd.read_csv(tdir / "T5_shap_thresholds.csv")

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
    fl.save(fig, root, cfg, "shap_dependence", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
