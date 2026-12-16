"""22_fig_workflow.py: Figure 2, methodological workflow as a standard flowchart.

Writes to paths.figures (formats in figures.formats):
  workflow   top-down flowchart with conventional symbols (ISO 5807 style): rounded terminator = start / end,
             parallelogram = input data, rectangle = process, diamond = decision, document shape = output.
             Horizontal swim bands name the stages (input, pre-processing, land cover and LST, analysis,
             output). The two decisions are the project's quality gates: land-cover accuracy
             (lulc.reference_sample.gate) and per-scene LST RMSE against the Collection 2 ST product
             (lst.validation.gate_rmse_k). No "No" loops are drawn: both validated maps passed, and the scene
             check is a report that removes nothing (D-44 note). A symbol legend sits below the chart. Colours in figures.workflow; method parameters in the boxes come from
             src/config.yaml.
Run:  python src/python/22_fig_workflow.py [--root DIR]
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figlib as fl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

X0, X1 = 12.0, 188.0            # mm: content area right of the stage strip
STRIP = 9.0                     # mm: width of the stage label strip


class Chart:
    def __init__(self, ax, W, F):
        self.ax, self.W, self.F = ax, W, F
        self.fs = F["font_size"]

    # ---- symbols -------------------------------------------------------------------------------
    def _text(self, x, y, title, body, color, bold_color=None, size=None):
        s = size or self.fs
        if title and body:
            n = body.count("\n")                            # extra body lines beyond the first
            self.ax.text(x, y + 1.6 + 2.0 * n, title, ha="center", va="center", fontsize=s,
                         fontweight="bold", color=bold_color or color, zorder=4)
            if n:
                self.ax.text(x, y - 0.4 + 1.55 * n, body, ha="center", va="top", fontsize=s - 0.5, color=color,
                             linespacing=1.2, zorder=4)
            else:
                self.ax.text(x, y - 1.8, body, ha="center", va="center", fontsize=s - 0.5, color=color, zorder=4)
        else:
            self.ax.text(x, y, title or body, ha="center", va="center", fontsize=s, color=color,
                         fontweight="bold" if title else "normal", linespacing=1.2, zorder=4)

    def terminator(self, x, y, w, h, text):
        c = self.W["terminator"]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                         fc=c, ec=c, lw=0.8, zorder=3))
        self.ax.text(x, y, text, ha="center", va="center", color="white", fontweight="bold", fontsize=self.fs,
                     zorder=4)
        return dict(top=y + h / 2, bottom=y - h / 2, left=x - w / 2, right=x + w / 2, x=x, y=y)

    def data(self, x, y, w, h, title, body):
        fc, ec = self.W["data"]
        k = 2.6                                          # skew (mm)
        self.ax.add_patch(Polygon([(x - w / 2 + k, y + h / 2), (x + w / 2, y + h / 2), (x + w / 2 - k, y - h / 2),
                                   (x - w / 2, y - h / 2)], closed=True, fc=fc, ec=ec, lw=0.8, zorder=3))
        self._text(x, y, title, body, self.W["ink"], ec)
        return dict(top=y + h / 2, bottom=y - h / 2, x=x, y=y)

    def process(self, x, y, w, h, title, body=None):
        fc, ec = self.W["process"]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                         fc=fc, ec=ec, lw=0.8, zorder=3))
        self._text(x, y, title, body, self.W["ink"], ec)
        return dict(top=y + h / 2, bottom=y - h / 2, left=x - w / 2, right=x + w / 2, x=x, y=y)

    def decision(self, x, y, w, h, text):
        fc, ec = self.W["decision"]
        self.ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                                  fc=fc, ec=ec, lw=0.8, zorder=3))
        self.ax.text(x, y, text, ha="center", va="center", fontsize=self.fs - 0.5, color=self.W["ink"],
                     linespacing=1.15, zorder=4)
        return dict(top=y + h / 2, bottom=y - h / 2, left=x - w / 2, right=x + w / 2, x=x, y=y)

    def document(self, x, y, w, h, title, body=None):
        fc, ec = self.W["output"]
        a = 1.4                                          # wave amplitude (mm)
        xs = np.linspace(x + w / 2, x - w / 2, 60)
        ys = (y - h / 2 + a) + a * np.sin(2 * np.pi * (xs - (x - w / 2)) / w)
        pts = [(x - w / 2, y + h / 2), (x + w / 2, y + h / 2)] + list(zip(xs, ys))
        self.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=0.8, zorder=3, joinstyle="round"))
        self._text(x, y + 0.6, title, body, self.W["ink"], ec)
        return dict(top=y + h / 2, bottom=y - h / 2 + a, x=x, y=y)

    # ---- connectors ----------------------------------------------------------------------------
    def path(self, pts, arrow=True):
        col = self.W["connector"]
        for p, q in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=0.7, solid_capstyle="butt", zorder=2)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if arrow else "-", mutation_scale=6,
                                          lw=0.7, color=col, shrinkA=0, shrinkB=0, zorder=2))

    def fan(self, sources, targets, ybus):
        """Orthogonal bus: each source bottom drops to ybus, the bus spans all, arrows drop to each target top."""
        xs = [s["x"] for s in sources] + [t["x"] for t in targets]
        for s in sources:
            self.path([(s["x"], s["bottom"]), (s["x"], ybus)], arrow=False)
        if min(xs) < max(xs):
            self.ax.plot([min(xs), max(xs)], [ybus, ybus], color=self.W["connector"], lw=0.7, zorder=2)
        for t in targets:
            self.path([(t["x"], ybus), (t["x"], t["top"])])

    def label(self, x, y, text, ha="center"):
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=self.fs - 0.5, color=self.W["connector"],
                     fontweight="bold", zorder=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    root = pathlib.Path(ap.parse_args().root)
    cfg = fl.load_cfg(root)
    F = cfg["figures"]
    W = F["workflow"]
    fl.setup(F)
    ep, at = cfg["lulc"]["epochs"], cfg["attribution"]
    g = cfg["lulc"]["reference_sample"]["gate"]
    y0, y1 = cfg["lst"]["years"]
    m0 = cfg["modis"]["years"][0]

    H = 158.0
    fig = plt.figure(figsize=(F["width_double_mm"] * fl.MM, H * fl.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, F["width_double_mm"])
    ax.set_ylim(-H + 1, 1)
    ax.axis("off")
    ch = Chart(ax, W, F)

    # stage bands (drawn first, behind everything)
    bands = [("Input", 0.5, -29.0), ("Pre-\nprocessing", -29.0, -46.0), ("Land cover and LST", -46.0, -110.0),
             ("Analysis", -110.0, -133.0), ("Output", -133.0, -148.0)]
    for i, (name, top, bot) in enumerate(bands):
        ax.add_patch(plt.Rectangle((0, bot), X1 + 1.5, top - bot, fc=W["band"][i % 2], ec="white", lw=0.8,
                                   zorder=0))
        ax.add_patch(plt.Rectangle((0, bot), STRIP, top - bot, fc=W["strip"], ec="white", lw=0.8, zorder=1))
        ax.text(STRIP / 2, (top + bot) / 2, name, rotation=90, ha="center", va="center", color="white",
                fontweight="bold", fontsize=F["font_size"] - 0.5, linespacing=1.0, zorder=2)

    cx = (X0 + X1) / 2
    start = ch.terminator(cx, -4.5, 74, 7, f"Riyadh study area, summers {y0} to {y1}")

    # input data
    n = 4
    w = (X1 - X0 - 3 * 4.0) / n
    xs = [X0 + w / 2 + i * (w + 4.0) for i in range(n)]
    inputs = [ch.data(xs[0], -20, w, 12, "Landsat Collection 2 L2", f"TM, ETM+, OLI, OLI-2\n{y0} to {y1}"),
              ch.data(xs[1], -20, w, 12, "MODIS Aqua MYD11A2", f"day and night LST\n{m0} to {y1}"),
              ch.data(xs[2], -20, w, 12, "ASTER GED v3", "land surface emissivity\nbare-soil component"),
              ch.data(xs[3], -20, w, 12, "Copernicus DEM, OSM", "elevation\nmajor roads")]
    ch.fan([start], inputs, -10.8)

    # pre-processing
    pre = ch.process(cx, -38, 150, 10, "Pre-processing",
                     "QA_PIXEL cloud and shadow mask  ·  June to August median composites  ·  "
                     "UTM zone 38N (EPSG:32638), 30 m")
    ch.fan(inputs, [pre], -30.8)

    # two columns: land cover (left) and land surface temperature (right)
    xL, xR, bw = X0 + 0.27 * (X1 - X0), X0 + 0.73 * (X1 - X0), 64.0
    p1 = ch.process(xL, -53, bw, 10, "Land cover classification",
                    f"Random Forest, {cfg['lulc']['rf_trees']} trees, 4 classes")
    p3 = ch.process(xR, -53, bw, 10, "Land surface temperature", "single-channel algorithm, ASTER GED emissivity")
    ch.fan([pre], [p1, p3], -45.6)
    k = cfg["lulc"]["majority_filter_kernel"]
    p2 = ch.process(xL, -66, bw, 10, "Post-classification", f"{k} x {k} majority filter, temporal consistency rule")
    p4 = ch.process(xR, -66, bw, 10, "Validation", "Landsat C2 ST and MODIS MYD11A2")
    ch.path([(xL, p1["bottom"]), (xL, p2["top"])])
    ch.path([(xR, p3["bottom"]), (xR, p4["top"])])
    d1 = ch.decision(xL, -83, 46, 17, f"OA ≥ {g['overall_min']:.2f} and\nbuilt-up UA ≥ {g['builtup_ua_min']:.2f}?\n(2013, 2025)")
    d2 = ch.decision(xR, -83, 46, 17, f"Scene RMSE\n< {cfg['lst']['validation']['gate_rmse_k']:g} K?\n(report only)")
    ch.path([(xL, p2["bottom"]), (xL, d1["top"])])
    ch.path([(xR, p4["bottom"]), (xR, d2["top"])])
    o1 = ch.document(xL, -100, bw, 12, "Land cover maps", f"{', '.join(map(str, ep))}; error-adjusted areas")
    o2 = ch.document(xR, -100, bw, 12, "Summer LST", f"Landsat {y0} to {y1}; MODIS day and night")
    ch.path([(xL, d1["bottom"]), (xL, o1["top"])])
    ch.path([(xR, d2["bottom"]), (xR, o2["top"])])
    ch.label(xL + 1.5, (d1["bottom"] + o1["top"]) / 2, "Yes", ha="left")
    ch.label(xR + 1.5, (d2["bottom"] + o2["top"]) / 2, "All scenes kept", ha="left")

    # analysis
    w4 = (X1 - X0 - 3 * 5.0) / 4
    xa = [X0 + w4 / 2 + i * (w4 + 5.0) for i in range(4)]
    an = [ch.process(xa[0], -122, w4, 14, "SUHI and thermal zones", "built-up minus barren ring\nUHI index zones"),
          ch.process(xa[1], -122, w4, 14, "Trend analysis", "Mann-Kendall test\nSen's slope"),
          ch.process(xa[2], -122, w4, 14, "Hot-spot analysis",
                     f"Getis-Ord Gi*, {cfg['hotspot']['distance_band_m'] / 1000:g} km band\npersistence"),
          ch.process(xa[3], -122, w4, 14, "Attribution",
                     f"RF, XGBoost, {at['cv_block_m'] // 1000} km spatial CV\nSHAP importance, thresholds")]
    ch.fan([o1, o2], an, -112.4)

    # output
    end = ch.terminator(cx, -141.5, 120, 7, "Land change, LST trends, day and night SUHI, hot spots and drivers")
    ch.fan(an, [end], -135.4)

    # symbol legend
    ly, lx0 = -153.0, X0 + 4
    items = [("terminator", "Start / end"), ("data", "Input data"), ("process", "Process"),
             ("decision", "Decision"), ("output", "Output")]
    step = (X1 - X0) / len(items)
    for i, (kind, txt) in enumerate(items):
        x = lx0 + i * step
        if kind == "terminator":
            ax.add_patch(FancyBboxPatch((x - 4, ly - 1.6), 8, 3.2, boxstyle="round,pad=0,rounding_size=1.6",
                                        fc=W["terminator"], ec=W["terminator"], lw=0.6))
        elif kind == "data":
            fc, ec = W["data"]
            ax.add_patch(Polygon([(x - 3, ly + 1.6), (x + 4, ly + 1.6), (x + 3, ly - 1.6), (x - 4, ly - 1.6)],
                                 closed=True, fc=fc, ec=ec, lw=0.6))
        elif kind == "process":
            fc, ec = W["process"]
            ax.add_patch(FancyBboxPatch((x - 4, ly - 1.6), 8, 3.2, boxstyle="round,pad=0,rounding_size=0.4",
                                        fc=fc, ec=ec, lw=0.6))
        elif kind == "decision":
            fc, ec = W["decision"]
            ax.add_patch(Polygon([(x, ly + 2.2), (x + 4, ly), (x, ly - 2.2), (x - 4, ly)], closed=True, fc=fc,
                                 ec=ec, lw=0.6))
        else:
            fc, ec = W["output"]
            xx = np.linspace(x + 4, x - 4, 30)
            yy = ly - 0.9 + 0.7 * np.sin(2 * np.pi * (xx - (x - 4)) / 8)
            ax.add_patch(Polygon([(x - 4, ly + 1.6), (x + 4, ly + 1.6)] + list(zip(xx, yy)), closed=True,
                                 fc=fc, ec=ec, lw=0.6))
        ax.text(x + 6, ly, txt, ha="left", va="center", fontsize=F["font_size"] - 0.5, color=W["ink"])

    written = []
    fl.save(fig, root, cfg, "workflow", written)
    print("\n".join(str(p.relative_to(root)) for p in written))


if __name__ == "__main__":
    main()
