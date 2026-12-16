"""Fig04_land_change.py: Figure 4, land-cover change 1989 to 2025.

(a) Alluvial flow of the four classes 1989-2001-2013-2025 from the transition matrices of the temporally
consistent maps (conversions in the colour of the new class); (b) built-up and (c) vegetation area per epoch:
corrected mapped area (line) and error-adjusted area with 95% CI for the validated epochs 2013 and 2025
(diamond and band; Olofsson et al. 2014, D-29).

Inputs (Data/tables/):  T3_areas_tc.csv, T3_areas.csv, T_transitions_1989_2001.csv,
                        T_transitions_2001_2013.csv, T_transitions_2013_2025.csv
Output:                 Figures/land_change.pdf, Figures/land_change.png
Run:                    python Fig04_land_change.py
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def main(root=ROOT):
    cfg = fl.load_cfg(root)
    fl.setup(cfg["figures"])
    written = []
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
                fl.ribbon(ax, i + nw / 2, i + 1 - nw / 2, out_y[src], out_y[src] + f, in_y[dst], in_y[dst] + f,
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
        fl.clean(bx, c, f"({chr(98 + k)}) {M['lulc_labels'][cd]} area (km²)")
        if k == 0:
            bx.legend(loc="upper left", borderaxespad=0, handletextpad=0.4)
    fl.save(fig, root, cfg, "land_change", written)
    print("\n".join(str(p.relative_to(root)) for p in written))
    return written


if __name__ == "__main__":
    main()
