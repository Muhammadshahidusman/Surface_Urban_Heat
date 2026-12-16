"""
23_build_docs.py | Riyadh SUHI | Writing phase

Builds the two Word files for submission to Urban Climate from the manuscript sources:
  - main manuscript: title page, sections 1 to 6, declarations, references; Tables 1 to 6 and
    Figures 1 to 14 placed after the paragraph that first cites them (config manuscript.figure_placement)
  - supplementary material: full methods and results text (config manuscript.supp_sections), Tables S1 to S29,
    Figure S1 and the references cited there

Inputs
  manuscript.main_sections   markdown sections (HTML comments are dropped; an empty section becomes a TODO line)
  manuscript.captions        figure and table captions (manuscript/captions.md)
  manuscript.bib             references.bib; the reference list holds the entries cited in the text
  paths.tables, paths.figures   output tables (CSV) and figures (PNG, 600 dpi)

Outputs (manuscript.out_dir)
  Riyadh_SUHI_manuscript.docx, Riyadh_SUHI_supplementary.docx
  _build/main.md, _build/supp.md   the assembled markdown (for checking)
  _build/build_log.txt             placement of every figure and table, cited works missing from the bib

Equations: LaTeX in $$ ... $$ is converted by pandoc into native Word equations; \\tag{n} becomes (n).
Numbers in the tables are formatted from the CSVs only; nothing is typed by hand.

Run from the project root:  python src/python/23_build_docs.py
Needs pypandoc_binary (pandoc 3.x), python-docx, pandas, pyyaml.
"""
import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pypandoc
import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "src/config.yaml", encoding="utf-8"))
M = CFG["manuscript"]
TAB = ROOT / CFG["paths"]["tables"]
FIG = ROOT / CFG["paths"]["figures"]
OUT = ROOT / M["out_dir"]
BUILD = OUT / "_build"
PLAB = CFG["figures"]["predictor_labels"]
GLAB = CFG["figures"]["group_labels"]
CLASS = {"built_up": "Built-up", "vegetation": "Vegetation", "barren": "Barren", "water": "Water"}
CLASS_ORDER = ["built_up", "vegetation", "barren", "water"]
MINUS = "\u2212"
LOG = []
NOTES = {}           # label -> paragraph printed below a supplementary item (line "Note:" in captions.md)


# ----------------------------------------------------------------------------- number formatting
def num(x, d=2, sign=False):
    """Format a number with d decimals, a true minus sign and optional plus sign; blank for NaN."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if np.isinf(x):
        return "inf"
    if round(x, d) == 0:
        x = 0.0                       # no "-0.00"
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace("-", MINUS)


def pm(x, e, d=2):
    return "" if pd.isna(x) else f"{num(x, d)} ± {num(e, d)}"


def ci(x, lo, hi, d=2, sign=False):
    return "" if pd.isna(x) else f"{num(x, d, sign)} ({num(lo, d, sign)} to {num(hi, d, sign)})"


def pval(p):
    if pd.isna(p):
        return ""
    return "< 0.001" if p < 0.001 else num(p, 3)


def dlabel(name):
    """landsat90_1989 -> Landsat 1989; modis1km_2013_day -> MODIS 2013 day."""
    parts = name.split("_")
    return ("Landsat " if parts[0].startswith("landsat") else "MODIS ") + " ".join(parts[1:])


def flabel(f):
    if f.startswith("group:"):
        return f"{GLAB[f.split(':', 1)[1]]} (group)"
    if f.startswith("group_"):
        return f"{GLAB[f.split('_', 1)[1]]} (group)"
    return PLAB.get(f, f)


def md_table(df, bold_rows=()):
    """DataFrame of strings -> pipe table. Rows in bold_rows are sub-headers (bold, other cells blank)."""
    def esc(v):
        return str(v).replace("|", "\\|")
    cols = [esc(c) for c in df.columns]
    # relative column widths (pandoc reads them from the dashes): longest header word or cell, capped, padded
    width = [max([len(w) for w in str(c).split()] + [len(str(v)) for v in df.iloc[:, i]])
             for i, c in enumerate(cols)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("-" * (min(w, 28) + 6) for w in width) + "|"]
    for i, row in enumerate(df.itertuples(index=False)):
        cells = [esc(v) for v in row]
        if i in bold_rows:
            cells = [f"**{c}**" if c else "" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rd(name):
    return pd.read_csv(TAB / f"{name}.csv")


# ----------------------------------------------------------------------------- main tables
def t2_accuracy():
    o, c = rd("T2_accuracy_overall"), rd("T2_accuracy_class")
    rows = []
    for y in sorted(o.year):
        oy = o[o.year == y].iloc[0]
        for k, cl in enumerate(CLASS_ORDER):
            r = c[(c.year == y) & (c.class_name == cl)].iloc[0]
            rows.append([str(y) if k == 0 else "", pm(oy.overall_acc, oy.ci95, 3) if k == 0 else "",
                         CLASS[cl], f"{int(r.n_sample)}", pm(r.users_acc, r.users_ci95),
                         pm(r.producers_acc, r.producers_ci95)])
    return md_table(pd.DataFrame(rows, columns=["Epoch", "Overall accuracy", "Class", "Reference points",
                                                "User's accuracy", "Producer's accuracy"]))


def t3_areas():
    a, t = rd("T3_areas"), rd("T3_areas_tc")
    rows = []
    for y in sorted(a.year.unique()):
        for k, cl in enumerate(CLASS_ORDER):
            r = a[(a.year == y) & (a.class_name == cl)].iloc[0]
            tc = t[(t.year == y) & (t.class_name == cl)].mapped_km2_tc.iloc[0]
            d = 0 if (r.adjusted_km2 if pd.notna(r.adjusted_km2) else 0) >= 10 else 1
            rows.append([str(y) if k == 0 else "", CLASS[cl], num(r.mapped_km2, 1), num(tc, 1),
                         pm(r.adjusted_km2, r.adjusted_ci95_km2, d) if r.validated else "not validated"])
    return md_table(pd.DataFrame(rows, columns=["Epoch", "Class", "Mapped", "Mapped, corrected",
                                                "Error-adjusted (± 95% CI)"]))


def t4_transitions():
    s = rd("T_transitions_summary")
    rows = []
    for per in s.period.unique():
        for k, cl in enumerate(CLASS_ORDER):
            r = s[(s.period == per) & (s.class_name == cl)].iloc[0]
            rows.append([per.replace("-", " to ") if k == 0 else "", CLASS[cl], num(r.start_km2, 1),
                         num(r.end_km2, 1), num(r.persistence_km2, 1), num(r.gain_km2, 1), num(r.loss_km2, 1),
                         num(r.net_change_km2, 1, sign=True), num(r.swap_km2, 1)])
    return md_table(pd.DataFrame(rows, columns=["Interval", "Class", "Start", "End", "Persistence", "Gain",
                                                "Loss", "Net change", "Swap"]))


SERIES = {
    "landsat_suhi_all": "Landsat SUHI intensity, all pixels (°C)",
    "landsat_suhi_core": "Landsat SUHI intensity, core pixels (°C)",
    "modis_day_suhi": "MODIS day SUHI intensity (°C)",
    "modis_night_suhi": "MODIS night SUHI intensity (°C)",
    "landsat_mean_lst": "Landsat mean LST (°C)",
    "modis_day_mean_lst": "MODIS day mean LST (°C)",
    "modis_night_mean_lst": "MODIS night mean LST (°C)",
    "zone_share_extreme_cool": "Extreme cool zone share (%)",
    "zone_share_strong_cool": "Strong cool zone share (%)",
    "zone_share_weak_cool": "Weak cool zone share (%)",
    "zone_share_weak_hot": "Weak hot zone share (%)",
    "zone_share_strong_hot": "Strong hot zone share (%)",
    "zone_share_extreme_hot": "Extreme hot zone share (%)",
}
VARIANT = {
    "base": "Main analysis", "excl_2003_2010": "Without 2003 and 2010", "l89_only": "Landsat 8 and 9 only",
    "modis_to_2021": "MODIS to 2021", "fixed_map_2013": "Built-up map fixed at 2013",
    "fixed_map_2013_excl_2003_2010": "Map fixed at 2013, without 2003 and 2010",
    "fixed_map_2013_to_2021": "Map fixed at 2013, to 2021", "fixed_map_2025": "Built-up map fixed at 2025",
    "fixed_map_2025_excl_2003_2010": "Map fixed at 2025, without 2003 and 2010",
    "fixed_map_2025_to_2021": "Map fixed at 2025, to 2021", "doy_adjusted": "Scene day of year as covariate",
    "fixed_map_2001": "Built-up map fixed at 2001",
    "fixed_map_2001_excl_2003_2010": "Map fixed at 2001, without 2003 and 2010",
    "fixed_map_2001_to_2021": "Map fixed at 2001, to 2021",
    "fixed_map_1989": "Built-up map fixed at 1989",
    "fixed_map_1989_excl_2003_2010": "Map fixed at 1989, without 2003 and 2010",
    "fixed_map_1989_to_2021": "Map fixed at 1989, to 2021",
    "doy_adjusted_2003_2025": "Scene day of year as covariate, 2003 to 2025",
    "harmonised": "Landsat 5 harmonised", "harmonised_excl_2003_2010": "Landsat 5 harmonised, without 2003 and 2010",
    "doy_adjusted_harm": "Day of year covariate, Landsat 5 harmonised",
    "doy_adjusted_harm_2003_2025": "Day of year covariate, Landsat 5 harmonised, 2003 to 2025",
    "window_2003_2025": "Landsat 2003 to 2025",
}


def trend_rows(t):
    rows = []
    for r in t.itertuples(index=False):
        rows.append([SERIES.get(r.series, r.series), VARIANT.get(r.variant, r.variant),
                     f"{int(r.start)} to {int(r.end)}", f"{int(r.n)}",
                     ci(r.sen_slope_per_decade, r.ci95_low, r.ci95_high, 2, sign=True),
                     num(r.z, 2), pval(r.p), num(r.lag1_acf, 2)])
    return rows


def t5_trends():
    a = rd("T4_trends")
    t = a[a.variant == "base"].copy()
    t["o"] = t.series.map(list(SERIES).index).astype(float)
    # D-43: night SUHI on land built-up by 2001, and Landsat SUHI with the elevation-matched reference
    n = a[(a.series == "modis_night_suhi") & (a.variant == "fixed_map_2001")].copy()
    n["o"], n["series"] = list(SERIES).index("modis_night_suhi") + 0.5, "MODIS night SUHI intensity, 2001 map (°C)"
    b = CFG["suhi"]["reference_sensitivity"]["elevation_bin_m"]
    r = rd("T4_trends_reference_sensitivity")
    r = r[(r.series == "landsat_day") & (r.builtup_map.astype(str) == "latest") & (r.reference == f"elev_{b}m")
          & (r.period == "base")].copy()
    r["o"], r["variant"] = list(SERIES).index("landsat_suhi_core") + 0.5, "base"
    r["series"] = "Landsat SUHI intensity, elevation-matched reference (°C)"
    t = pd.concat([t, n, r[[k for k in t.columns if k in r.columns]]])
    rows = [[a_, c, d, e, f, g, h] for a_, _, c, d, e, f, g, h in trend_rows(t.sort_values("o"))]
    return md_table(pd.DataFrame(rows, columns=["Series", "Years", "n", "Sen's slope per decade (95% CI)",
                                                "Mann-Kendall z", "p", "Lag-1"]))


def perf_cell(p, ds, model, block, col):
    r = p[(p.dataset == ds) & (p.model == model) & (p.block == block)]
    if r.empty:
        raise KeyError(f"no score for {ds} {model} {block}")
    r = r.iloc[0]
    return pm(r[f"{col}_mean"], r[f"{col}_sd"], 2)


def dataset_order(names):
    return sorted(names, key=lambda n: (n.startswith("modis"), n))


def t6_performance():
    p = rd("T5_model_performance")
    rows = []
    for ds in dataset_order(p.dataset.unique()):
        n = p[(p.dataset == ds) & (p.model == "xgboost")].n_rows.iloc[0]
        rows.append([dlabel(ds), f"{int(n):,}", perf_cell(p, ds, "xgboost", "block_10km", "r2"),
                     perf_cell(p, ds, "xgboost", "block_10km", "rmse"), perf_cell(p, ds, "random_forest", "block_10km", "r2"),
                     perf_cell(p, ds, "random_forest", "block_10km", "rmse"), perf_cell(p, ds, "ols", "block_10km", "r2")])
    return md_table(pd.DataFrame(rows, columns=["Dataset", "Cells", "XGBoost R²", "XGBoost RMSE (°C)",
                                                "Random Forest R²", "Random Forest RMSE (°C)", "OLS R²"]))


# ----------------------------------------------------------------------------- supplementary tables
def s1_c2():
    t = rd("T_lst_c2_agreement")
    rows = [[{"all": "All"}.get(r.sensor, r.sensor.replace("L", "Landsat ")), r.years.replace("-", " to "),
             f"{int(r.n_scenes)}", num(r.pooled_bias_K, 2, sign=True), num(r.pooled_rmse_K, 2),
             num(r.median_scene_rmse_K, 2), num(r.p95_scene_rmse_K, 2), num(r.max_scene_rmse_K, 2),
             f"{int(r.scenes_over_gate)}", num(r.mean_ged_minus_ndvi_K, 3, sign=True)] for r in t.itertuples()]
    return md_table(pd.DataFrame(rows, columns=["Sensor", "Years", "Scenes", "Bias (K)", "RMSE (K)",
                                                "Median scene RMSE (K)", "95th percentile scene RMSE (K)",
                                                "Maximum scene RMSE (K)", "Scenes at or above 2 K",
                                                "ASTER GED minus NDVI threshold (K)"]))


def s2_modis():
    t = rd("T_lst_validation")
    rows = []
    for r in t.itertuples():
        sensor = r.sensor.replace("L", "Landsat ").replace("+", " and ")
        if r.n_cells == 0 or pd.isna(r.spatial_r):
            rows.append([str(r.year), sensor, "0", "", "", "", "", "", "", ""])
            continue
        rows.append([str(r.year), sensor, f"{int(r.n_cells):,}", num(r.landsat_mean_C, 2), num(r.modis_day_mean_C, 2),
                     num(r.offset_modis_minus_landsat_C, 2, sign=True), num(r.offset_sd_C, 2), num(r.spatial_r, 2),
                     num(r.rmse_after_offset_C, 2), num(r.slope_modis_on_landsat, 2)])
    return md_table(pd.DataFrame(rows, columns=["Summer", "Landsat sensor", "Cells", "Landsat mean (°C)",
                                                "MODIS day mean (°C)", "Offset, MODIS minus Landsat (°C)",
                                                "Offset SD (°C)", "Spatial r", "RMSE after offset (°C)",
                                                "Slope, MODIS on Landsat"]))


def s3_trends():
    t = rd("T4_trends")
    t["o"] = t.series.map(list(SERIES).index)
    t = t.sort_values(["o"], kind="stable")
    return md_table(pd.DataFrame(trend_rows(t), columns=["Series", "Variant", "Years", "n",
                                                         "Sen's slope per decade (95% CI)", "z", "p", "Lag-1"]))


STRATUM = {"aoi_all": "Whole study area", "reference_zone": "Reference zone",
           "builtup_by_1989": "Built-up by 1989", "builtup_new_1989_2001": "Built up 1989 to 2001",
           "builtup_new_2001_2013": "Built up 2001 to 2013", "builtup_new_2013_2025": "Built up 2013 to 2025",
           "barren_stable_outside_reference": "Stable barren outside the reference zone",
           "vegetation_2025": "Vegetation in 2025"}
PVAR = {"absolute": "Absolute", "absolute_harmonised": "Absolute, Landsat 5 harmonised",
        "absolute_harmonised_no_l7": "Absolute, harmonised, no L7", "relative": "Relative",
        "relative_no_l7": "Relative, no L7"}


def s4_pixel_trends():
    t = rd("T4_pixel_trends_summary")
    rows = []
    for v in t.variant.unique():
        for k, r in enumerate(t[t.variant == v].itertuples()):
            rows.append([PVAR.get(v, v) if k == 0 else "", STRATUM.get(r.stratum, r.stratum), num(r.km2_tested, 1),
                         f"{num(r.slope_median, 2, True)} ({num(r.slope_p25, 2, True)} to {num(r.slope_p75, 2, True)})",
                         num(r.pct_sig_pos, 1), num(r.pct_sig_neg, 1), num(r.pct_fdr_pos, 1), num(r.pct_fdr_neg, 1)])
    return md_table(pd.DataFrame(rows, columns=["Variant", "Stratum", "Area tested (km²)",
                                                "Median slope (IQR)", "Positive (%)", "Negative (%)",
                                                "Positive after FDR (%)", "Negative after FDR (%)"]))


TARGET = {"hot_zone_share": "Hot-zone share", "cool_zone_share": "Cool-zone share",
          "mean_normalised_index": "Mean normalised index"}


def s5_zone_correlation():
    z = rd("T_zone_correlation")
    z = z[(z.analysis == "spatial") & (z.cell_m == CFG["zone_correlation"]["inference_cell_m"])]
    years = sorted(z.year.unique())
    rows = []
    for cl in CLASS_ORDER:
        for k, tg in enumerate(TARGET):
            cells = []
            for y in years:
                r = z[(z.lulc_class == cl) & (z.target == tg) & (z.year == y)].iloc[0]
                cells.append(f"{num(r.r, 2, True)} ({pval(r.p)})")
            rows.append([CLASS[cl] if k == 0 else "", TARGET[tg]] + cells)
    return md_table(pd.DataFrame(rows, columns=["Land cover fraction", "Zone metric"] + [str(int(y)) for y in years]))


def s6_hotspots():
    h = rd("T4_hotspots")
    h = h[h.group != "all_valid"]
    grp = {"hot": "Hot spot", "cold": "Cold spot", "not_significant": "Not significant"}
    dom = {"aoi": "Whole study area", "urban": "Urban core"}
    rows = []
    for (d, y), g in h.groupby(["domain", "year"], sort=False):
        for k, r in enumerate(g.itertuples()):
            rows.append([dom.get(d, d) if k == 0 and y == h[h.domain == d].year.min() else "",
                         str(int(y)) if k == 0 else "", grp.get(r.group, r.group), num(r.km2, 1),
                         num(r.pct_of_valid, 1), num(r.lst_mean_C, 2), num(r.gi_z_mean, 2, True),
                         num(r.frac_built_up_mean, 2), num(r.frac_vegetation_mean, 3), num(r.frac_barren_mean, 2),
                         num(r.frac_water_mean, 4)])
    return md_table(pd.DataFrame(rows, columns=["Domain", "Year", "Group", "Area (km²)", "Valid cells (%)",
                                                "Mean LST (°C)", "Mean z", "Built-up", "Vegetation", "Barren",
                                                "Water"]))


MODEL = {"xgboost": "XGBoost", "random_forest": "Random Forest", "ols": "OLS", "mean": "Mean baseline"}


def s7_performance():
    p = rd("T5_model_performance")
    rows = []
    for ds in dataset_order(p.dataset.unique()):
        for k, (b, g) in enumerate(p[p.dataset == ds].groupby("block", sort=False)):
            for j, r in enumerate(g.itertuples()):
                rows.append([dlabel(ds) if k == 0 and j == 0 else "", b.replace("block_", "").replace("km", " km")
                             if j == 0 else "", MODEL.get(r.model, r.model), f"{int(r.n_rows):,}",
                             pm(r.r2_mean, r.r2_sd), pm(r.rmse_mean, r.rmse_sd), pm(r.mae_mean, r.mae_sd)])
    return md_table(pd.DataFrame(rows, columns=["Dataset", "Blocks", "Model", "Cells", "R²", "RMSE (°C)",
                                                "MAE (°C)"]))


def s8_vif():
    c = rd("T_collinearity")
    c = c[c.set == "without_frac_barren"]
    c["ds"] = c.grid.str.replace("landsat90", "Landsat").str.replace("modis1km", "MODIS") + " " + c.epoch.astype(str)
    order = [p for p in CFG["attribution"]["predictors"] if p in set(c.predictor)]
    cols = list(dict.fromkeys(c.ds))
    rows = [[PLAB.get(p, p)] + [num(c[(c.predictor == p) & (c.ds == d)].vif.iloc[0], 1) for d in cols] for p in order]
    return md_table(pd.DataFrame(rows, columns=["Predictor"] + cols))


def feature_order(features):
    preds = CFG["attribution"]["predictors"]
    groups = [f"group:{g}" for g in CFG["attribution"]["shap_groups"]]
    alt = [f"group_{g}" for g in CFG["attribution"]["shap_groups"]]
    seq = preds + groups + alt
    return [f for f in seq if f in set(features)]


def block_table(blocks, first_col):
    """blocks: list of (header list, rows). The first block's header is the table header; later headers are
    bold sub-header rows."""
    rows, bold = [], []
    for i, (hdr, body) in enumerate(blocks):
        if i > 0:
            bold.append(len(rows))
            rows.append(hdr)
        rows.extend(body)
    return md_table(pd.DataFrame(rows, columns=blocks[0][0]), bold_rows=bold)


def s9_importance():
    s = rd("T5_shap_importance")
    s = s[s.model == "xgboost"]
    blocks = []
    for kind in ["landsat", "modis"]:
        dss = dataset_order([d for d in s.dataset.unique() if d.startswith(kind)])
        hdr = ["Predictor"] + [dlabel(d) for d in dss]
        body = []
        for f in feature_order(s.feature.unique()):
            row = [flabel(f)]
            for d in dss:
                r = s[(s.dataset == d) & (s.feature == f)]
                row.append("" if r.empty else ci(100 * r.share.iloc[0], 100 * r.share_ci_low.iloc[0],
                                                 100 * r.share_ci_high.iloc[0], 1))
            body.append(row)
        blocks.append((hdr, body))
    return block_table(blocks, "Predictor")


def s10_change():
    s = rd("T_shap_change")
    blocks = []
    for kind, comps in [("Landsat", ["epoch_to_epoch", "first_to_last_epoch"]),
                        ("MODIS", ["day_to_night", "modis_day_epochs", "modis_night_epochs"])]:
        g = s[s.comparison.isin(comps)]
        pairs = list(dict.fromkeys(zip(g["from"], g["to"])))
        hdr = ["Predictor"] + [f"{dlabel(a)} to {dlabel(b).replace('Landsat ', '').replace('MODIS ', '')}"
                               for a, b in pairs]
        body = []
        for f in feature_order(g.feature.unique()):
            row = [flabel(f)]
            for a, b in pairs:
                r = g[(g["from"] == a) & (g["to"] == b) & (g.feature == f)].iloc[0]
                txt = ci(100 * r.change, 100 * r.ci_low, 100 * r.ci_high, 1, sign=True)
                row.append(f"**{txt}**" if r.ci_excludes_zero else txt)
            body.append(row)
        blocks.append((hdr, body))
    return block_table(blocks, "Predictor")


def s11_interactions():
    t = rd("T5_shap_interactions")
    t = t[t.a != t.b]
    rows = []
    for ds in dataset_order(t.dataset.unique()):
        top = t[t.dataset == ds].nlargest(5, "mean_abs_interaction")
        for k, r in enumerate(top.itertuples()):
            rows.append([dlabel(ds) if k == 0 else "", str(k + 1), f"{flabel(r.a)} × {flabel(r.b)}",
                         num(r.mean_abs_interaction, 3)])
    return md_table(pd.DataFrame(rows, columns=["Dataset", "Rank", "Predictor pair", "Mean absolute interaction (°C)"]))


def s12_thresholds():
    t = rd("T5_shap_thresholds")
    rows = []
    for ds in dataset_order(t.dataset.unique()):
        for k, r in enumerate(t[t.dataset == ds].itertuples()):
            first = ci(r.first_crossing, r.first_crossing_ci_low, r.first_crossing_ci_high, 3) \
                if pd.notna(r.first_crossing) else "none"
            rows.append([dlabel(ds) if k == 0 else "", flabel(r.feature), f"{int(r.n_crossings)}",
                         "yes" if r.crossing_robust and r.single_threshold else "no", first,
                         num(100 * r.boot_share_with_crossing, 0), num(r.shap_below_first, 3, True),
                         num(r.shap_above_first, 3, True)])
    return md_table(pd.DataFrame(rows, columns=["Dataset", "Predictor", "Crossings", "Robust single threshold",
                                                "First crossing (95% CI)", "Replicates with a crossing (%)",
                                                "Mean SHAP below (°C)", "Mean SHAP above (°C)"]))


def s13_comparability():
    c = rd("T_reference_comparability")
    rows = [["Reference zone" if r.zone == "reference" else f"Built-up land, {r.zone.split('_')[1]}", num(r.km2, 1),
             f"{num(r.elev_mean_m, 0)} ({num(r.elev_p10_m, 0)} to {num(r.elev_p90_m, 0)})",
             num(r.pct_path166_only, 1), num(r.pct_both_paths, 1), num(r.pct_path165_only, 1)] for r in c.itertuples()]
    return md_table(pd.DataFrame(rows, columns=["Zone", "Area (km²)", "Elevation (m)", "Path 166 only (%)",
                                                "Both paths (%)", "Path 165 only (%)"]))


def s14_reference():
    t = rd("T4_trends_reference_sensitivity")
    t["builtup_map"] = t.builtup_map.astype(str)
    ser = {"landsat_day": "Landsat day", "modis_day": "MODIS day", "modis_night": "MODIS night"}

    def ref(v):
        if v == "raw":
            return "As defined"
        m = re.match(r"(?:(path|overlap)_?)?(?:elev_(\d+)m)?$", v)
        base = {"path": "Path", "overlap": "Path overlap", None: ""}[m.group(1)]
        return " and ".join(x for x in (base, f"elevation, {m.group(2)} m" if m.group(2) else "") if x).capitalize()

    rows, bold = [], []
    for (s, b), g in t.groupby(["series", "builtup_map"], sort=False):
        bold.append(len(rows))
        rows.append([f"{ser[s]}, {'updated maps' if b == 'latest' else b + ' map'}"] + [""] * 6)
        for v in g.reference.unique():
            x = g[g.reference == v].set_index("period")
            f, q = x.loc["base"], x.loc["excl_2003_2010" if s == "landsat_day" else "to_2021"]
            rows.append([ref(v), f"{int(f.n)}", num(f["mean"], 2, True),
                         ci(f.sen_slope_per_decade, f.ci95_low, f.ci95_high, 2, sign=True), pval(f.p),
                         ci(q.sen_slope_per_decade, q.ci95_low, q.ci95_high, 2, sign=True), pval(q.p)])
    return md_table(pd.DataFrame(rows, columns=["Series, map and reference", "n", "Mean (°C)",
                                                "Full series, slope (95% CI)", "p", "Shorter series, slope (95% CI)",
                                                "p "]), bold_rows=bold)


def s15_path():
    """SHAP shares of the Landsat models with and without the predictors of path coverage (D-44)."""
    pc = CFG["attribution"]["path_check"]
    t, cv = pd.read_csv(ROOT / pc["table"]), pd.read_csv(ROOT / pc["cv_table"])
    names = {"base": "base", "path": "path"}
    dss = dataset_order(t.dataset.unique())
    keep = [f"group:{g}" for g in CFG["attribution"]["shap_groups"]] + ["group:path", "elevation", "dist_city_centre"]
    lab = {"group:path": "Landsat path coverage (group)"}
    blocks = []
    for m in names:
        g = t[t.model == m].set_index(["dataset", "feature"])
        body = []
        for f in keep:
            if (dss[0], f) not in g.index:
                continue
            body.append([lab[f] if f in lab else flabel(f)] + [ci(*(100 * g.loc[(d, f), k] for k in ("share", "ci_low", "ci_high")), 1)
                                                  for d in dss])
        r = cv[cv.model == m].groupby("dataset").r2.agg(["mean", "std"])
        body.append(["R²"] + [pm(r.loc[d, "mean"], r.loc[d, "std"], 2) for d in dss])
        blocks.append(([f"Model: {m}"] + [dlabel(d) for d in dss], body))
    return block_table(blocks, "Model")


ZONES = ["extreme_cool", "strong_cool", "weak_cool", "weak_hot", "strong_hot", "extreme_hot"]


def zlab(z):
    return z.replace("_", " ").capitalize()


def s16_scenes():
    t = pd.read_csv(ROOT / "data/interim/epoch_scene_list.csv")
    t = t[t.use == "yes"].sort_values(["epoch", "date", "tile"])
    seen, rows = set(), []
    for r in t.itertuples():
        rows.append(["" if r.epoch in seen else str(r.epoch), r.sensor.replace("L", "Landsat "), r.date, r.tile,
                     num(r.cloud_cover_scene, 1), num(100 * r.aoi_clear_frac, 1)])
        seen.add(r.epoch)
    return md_table(pd.DataFrame(rows, columns=["Epoch", "Sensor", "Date", "Tile", "Cloud cover (%)",
                                                "Clear share of study area (%)"]))


def s17_annual_scenes():
    s = pd.read_csv(ROOT / "outputs/qc/lst_scene_stats_all_v2.csv", usecols=["sensor", "year", "path"])
    d = rd("T4_scene_doy").set_index("year")
    z = rd("T_zone_areas").drop_duplicates("year").set_index("year")
    rows = []
    for y, g in s.groupby("year"):
        flag = "incomplete" if z.loc[y, "incomplete_year"] else "thin" if z.loc[y, "thin_year"] else ""
        rows.append([str(y), ", ".join(x.replace("L", "Landsat ") for x in sorted(g.sensor.unique())), str(len(g)),
                     str(int((g.path == 165).sum())), str(int((g.path == 166).sum())),
                     num(d.loc[y, "mean_scene_doy"], 1), num(z.loc[y, "aoi_valid_pct"], 1), flag])
    return md_table(pd.DataFrame(rows, columns=["Year", "Sensors", "Scenes", "Path 165", "Path 166",
                                                "Mean day of year", "Valid area (%)", "Coverage"]))


def s18_confusion():
    blocks = []
    for tag in ("E3_2013", "E4_2025"):
        t = pd.read_csv(TAB / f"T2_confusion_{tag}.csv").set_index("map_class")
        body = [[CLASS[CLASS_ORDER[i]]] + [f"{int(v)}" for v in t.iloc[i]] + [f"{int(t.iloc[i].sum())}"] for i in range(4)]
        body.append(["Total"] + [f"{int(v)}" for v in t.sum()] + [f"{int(t.to_numpy().sum())}"])
        blocks.append(([f"Map {tag[-4:]}"] + [CLASS[c] for c in CLASS_ORDER] + ["Total"], body))
    return block_table(blocks, "Map")


def s19_consistency():
    t = rd("T_temporal_consistency")
    return md_table(pd.DataFrame([[str(r.year), num(r.km2_reset, 1), num(r.builtup_km2_frozen, 1), num(r.builtup_km2_tc, 1),
                                   num(r.barren_km2_frozen, 1), num(r.barren_km2_tc, 1)] for r in t.itertuples()],
                                 columns=["Epoch", "Reset area", "Built-up, before", "Built-up, after", "Barren, before",
                                          "Barren, after"]))


def s20_matrices():
    blocks = []
    for a, b in ((1989, 2001), (2001, 2013), (2013, 2025), (1989, 2025)):
        t = pd.read_csv(TAB / f"T_transitions_{a}_{b}.csv").set_index(f"from_{a}").loc[CLASS_ORDER, CLASS_ORDER]
        body = [[CLASS[c]] + [num(v, 1) for v in t.loc[c]] + [num(t.loc[c].sum(), 1)] for c in CLASS_ORDER]
        body.append(["Total"] + [num(v, 1) for v in t.sum()] + [num(t.to_numpy().sum(), 1)])
        blocks.append(([f"{a} to {b}"] + [CLASS[c] for c in CLASS_ORDER] + ["Total"], body))
    return block_table(blocks, "Interval")


def s21_adjusted():
    t = rd("T3_adjusted_change")
    return md_table(pd.DataFrame([[CLASS[r.class_name], f"{num(r.adjusted_change_km2, 0, True)} ± {num(r.ci95_km2, 0)}",
                                   num(r.mapped_change_km2, 1, True), num(r.mapped_change_tc_km2, 1, True),
                                   "yes" if r.ci_excludes_zero else "no"] for r in t.itertuples()],
                                 columns=["Class", "Error-adjusted change (± 95% CI)", "Mapped change",
                                          "Mapped change, corrected maps", "CI excludes zero"]))


def s22_suhi():
    t, v = rd("T_suhi_series"), rd("T_suhi_reference_sensitivity")
    b = CFG["suhi"]["reference_sensitivity"]["elevation_bin_m"]
    v = v[(v.sensor == "landsat_day") & (v.builtup_map.astype(str) == "latest") & (v.variant == f"elev_{b}m")]
    e = v.set_index("year").suhi_C
    return md_table(pd.DataFrame([[str(r.year), str(r.builtup_epoch), num(r.landsat_suhi_C_all, 2, True),
                                   num(r.landsat_suhi_C_core, 2, True), num(e.get(r.year, np.nan), 2, True),
                                   num(r.modis_day_suhi_C, 2, True), num(r.modis_night_suhi_C, 2, True)]
                                  for r in t.itertuples()],
                                 columns=["Year", "Map", "Landsat day", "Landsat day, core", "Landsat day, matched",
                                          "MODIS day", "MODIS night"]))


def s23_zones():
    t = rd("T_zone_areas")
    rows = []
    for y, g in t.groupby("year"):
        sh = g.set_index("zone_name").share_pct
        rows.append([str(y), num(g.lst_mean_C.iloc[0], 2), num(g.lst_sd_C.iloc[0], 2)] + [num(sh.get(z, 0.0), 1) for z in ZONES])
    return md_table(pd.DataFrame(rows, columns=["Year", "Mean LST (°C)", "SD (°C)"] + [zlab(z) for z in ZONES]))


def s24_zone_cover():
    t = rd("T_zone_composition")
    rows = []
    for y in sorted(t.year.unique()):
        for k, z in enumerate(ZONES):
            g = t[(t.year == y) & (t.zone_name == z)].set_index("lulc_class")
            rows.append([str(y) if k == 0 else "", zlab(z), num(g.km2.sum(), 1)]
                        + [num(g.pct_of_zone.get(c, 0.0), 1) for c in CLASS_ORDER])
    return md_table(pd.DataFrame(rows, columns=["Epoch", "Zone", "Area (km²)"] + [CLASS[c] for c in CLASS_ORDER]))


def s25_persistence():
    t = rd("T4_hotspot_frequency")
    dom = {"aoi": "Whole study area", "urban": "Urban core"}
    blocks = []
    for d in ("aoi", "urban"):
        body = []
        for st, lab in (("epochs", "{} of 4 epochs"), ("annual", "{} of summers")):
            g = t[(t.domain == d) & (t.set == st)]
            for c in dict.fromkeys(g["count"].astype(str)):
                v = {k: g[(g.kind == k) & (g["count"].astype(str) == c)].iloc[0] for k in ("hot", "cold")}
                body.append([lab.format(c).replace("share ", "").replace("1 (every year) of summers", "every summer")
                             .replace("-<1 of", " to <1 of").replace(" of summers", " (share of summers)")]
                            + [num(v[k][q], 1) for k in ("hot", "cold") for q in ("km2", "pct")])
        blocks.append(([dom[d], "Hot (km²)", "Hot (%)", "Cold (km²)", "Cold (%)"], body))
    return block_table(blocks, "Domain")


def s26_range():
    t = rd("T_autocorr_summary")
    return md_table(pd.DataFrame([[str(r.year), f"{int(r.cells):,}", num(r.variance, 2), num(r.nugget, 2), num(r.c_local, 2),
                                   num(r.range_local_m / 1000, 2), num(r.c_regional, 2), num(r.range_regional_m / 1000, 0)]
                                  for r in t.itertuples()],
                                 columns=["Year", "Cells", "Variance (°C²)", "Nugget", "Local sill", "Local range (km)",
                                          "Regional sill", "Regional range (km)"]))


def s27_cells():
    t = rd("T5_predictor_cells")
    return md_table(pd.DataFrame([["Landsat, 90 m" if r.grid.startswith("landsat") else "MODIS, 1 km", str(r.epoch),
                                   f"{int(r.cells_inside):,}", f"{int(r.cells_complete):,}", num(r.pct_complete, 1),
                                   str(int(r.n_blocks_10km))] for r in t.sort_values(["grid", "epoch"]).itertuples()],
                                 columns=["Grid", "Epoch", "Cells in the study area", "Complete cells", "Complete (%)",
                                          "10 km blocks"]))


def s28_params():
    t = rd("T5_best_params").set_index(["dataset", "model"])
    rows = []
    for d in dataset_order(dict.fromkeys(k[0] for k in t.index)):
        x, f = (json.loads(t.loc[(d, m), "params"]) for m in ("xgboost", "random_forest"))
        rows.append([dlabel(d), str(x["max_depth"]), str(x["min_child_weight"]), num(f["max_features"], 2),
                     str(f["min_samples_leaf"])])
    return md_table(pd.DataFrame(rows, columns=["Model", "XGBoost, maximum depth", "XGBoost, minimum child weight",
                                                "Random Forest, share of predictors per split",
                                                "Random Forest, minimum leaf size"]))


def s29_spearman():
    t = rd("T_collinearity_spearman")
    t = t[(t.grid == "landsat90") & (t.epoch == t.epoch.max())]
    v = {**{(r.a, r.b): r.spearman for r in t.itertuples()}, **{(r.b, r.a): r.spearman for r in t.itertuples()}}
    ps = [p for p in CFG["attribution"]["predictors"] if any(p in k for k in v)]
    rows = [[f"{i + 1}. {PLAB.get(p, p)}"] + [num(v[(p, q)], 2, True) if j < i else "" for j, q in enumerate(ps[:-1])]
            for i, p in enumerate(ps)]
    return md_table(pd.DataFrame(rows, columns=["Predictor"] + [str(j + 1) for j in range(len(ps) - 1)]))


BUILDERS = {k: v for k, v in globals().items() if re.match(r"^(t\d|s\d+)_", k) and callable(v)}


# ----------------------------------------------------------------------------- captions
def read_captions():
    txt = re.sub(r"<!--.*?-->", "", open(ROOT / M["captions"], encoding="utf-8").read(), flags=re.S)
    items = {}
    for m in re.finditer(r"^## (.+?) \| (\S+)\s*\n(.*?)(?=^## |\Z)", txt, flags=re.S | re.M):
        cap, _, note = m.group(3).partition("\nNote:")
        items[m.group(1).strip()] = (m.group(2).strip(), " ".join(cap.split()))
        if note.strip():
            NOTES[m.group(1).strip()] = " ".join(note.split())
    return items


def item_markdown(label, key, caption):
    if label.startswith("Fig"):
        png = FIG / f"{key}.png"
        if not png.exists():
            raise FileNotFoundError(png)
        return f"![**{label}.** {caption}]({png.as_posix()}){{width={M['figure_width_cm']}cm}}"
    return f"{BUILDERS[key]()}\n\nTable: **{label}.** {caption}"


# ----------------------------------------------------------------------------- bibliography
ACC = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304", ".": "\u0307",
       "u": "\u0306", "v": "\u030C", "c": "\u0327", "H": "\u030B"}


def delatex(s):
    s = re.sub(r"\{\\([uvcH])\{(\w)\}\}", lambda m: m.group(2) + ACC[m.group(1)], s)
    s = re.sub(r"\{\\(['`^\"~=.])\{?(\w)\}?\}", lambda m: m.group(2) + ACC[m.group(1)], s)
    s = re.sub(r"\\(['`^\"~=.])\{?(\w)\}?", lambda m: m.group(2) + ACC[m.group(1)], s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = s.replace("--", "-").replace("{", "").replace("}", "").replace("\\&", "&")
    return unicodedata.normalize("NFC", s)


def parse_bib(path):
    entries = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"@(\w+)\{([^,]+),(.*)\}\s*$", line.strip())
        if not m:
            continue
        typ, key, body = m.groups()
        fields, i = {}, 0
        while i < len(body):
            fm = re.match(r"\s*,?\s*(\w+)\s*=\s*\{", body[i:])
            if not fm:
                break
            name, j, depth = fm.group(1).lower(), i + fm.end(), 1
            k = j
            while depth:
                depth += {"{": 1, "}": -1}.get(body[k], 0)
                k += 1
            fields[name] = body[j:k - 1]
            i = k
        fields.update(type=typ.lower(), key=key)
        entries.append(fields)
    return entries


def authors(f):
    raw = f.get("author", "")
    if raw.startswith("{") and raw.endswith("}"):
        return [delatex(raw)], delatex(raw)
    out = []
    for a in raw.split(" and "):
        a = delatex(a.strip())
        if "," in a:
            last, first = [x.strip() for x in a.split(",", 1)]
            out.append(f"{last}, {first.replace('. ', '.')}")
        else:
            out.append(a)
    return out, out[0].split(",")[0]


def format_ref(f):
    """Reference in the style of the proposal: author (year). Title. *Journal, volume*(issue), pages. DOI."""
    raw = f.get("author", "")
    if raw.startswith("{"):
        names = delatex(raw)
    else:
        au = [delatex(a.strip()) for a in raw.split(" and ")]
        etal, au = "others" in au, [a for a in au if a != "others"]
        names = ", ".join(au) + ", et al." if etal else au[0] if len(au) == 1 else ", ".join(au[:-1]) + ", & " + au[-1]
    title = delatex(f.get("title", "")).rstrip(".")
    end = "" if title.endswith("?") else "."
    s = f"{names.rstrip('.')}. ({f.get('year', 'n.d.')}). " if not raw.startswith("{") else f"{names}. ({f.get('year', 'n.d.')}). "
    if f["type"] == "article":
        s += f"{title}{end} *{delatex(f.get('journal', ''))}*"
        if f.get("volume"):
            s += f", *{f['volume']}*" + (f"({f['number']})" if f.get("number") else "")
        s += (f", {delatex(f['pages'])}" if f.get("pages") else "") + "."
    elif f["type"] == "inproceedings":
        s += f"{title}{end} In *{delatex(f.get('booktitle', ''))}*" + (f" (pp. {delatex(f['pages'])})." if f.get("pages") else ".")
    elif f["type"] == "book":
        ed = f" ({f['edition']}th ed.)" if f.get("edition") else ""
        s += f"*{title}*{ed}. {delatex(f.get('publisher', ''))}" + (f", {delatex(f['address'])}" if f.get("address") else "") + "."
    else:
        pub = f.get("publisher") or f.get("institution") or f.get("howpublished") or ""
        s += f"*{title}*{end}" + (f" {delatex(pub)}" + ("" if "url" in pub else ".") if pub else "")
    if f.get("doi"):
        s += f" https://doi.org/{f['doi']}"
    return s


def format_ref_plain(f):
    au, _ = authors(f)
    names = ", ".join(x for x in au if x != "others") + (", et al." if "others" in au else "")
    s = f"{names}, {f.get('year', 'n.d.')}. {delatex(f.get('title', '')).rstrip('.')}"
    s += "" if s.endswith("?") else "."
    if f["type"] == "inproceedings":
        s += f" In: {delatex(f.get('booktitle', ''))}"
        s += f", pp. {delatex(f['pages'])}." if f.get("pages") else "."
    elif f["type"] == "book":
        ed = f" {f['edition']}th ed." if f.get("edition") else ""
        s += f"{ed} {delatex(f.get('publisher', ''))}" + (f", {delatex(f['address'])}" if f.get("address") else "") + "."
    elif f["type"] == "article":
        s += f" {delatex(f.get('journal', ''))}"
        if f.get("volume"):
            s += f" {f['volume']}"
        if f.get("number"):
            s += f" ({f['number']})"
        if f.get("pages"):
            s += f", {delatex(f['pages'])}"
        s += "."
    elif f.get("publisher") or f.get("howpublished") or f.get("institution"):
        s += f" {delatex(f.get('publisher') or f.get('institution') or f.get('howpublished'))}."
    if f.get("doi"):
        s += f" https://doi.org/{f['doi']}"
    elif f.get("url"):
        s += f" {delatex(f['url'])}"
    return s


STOP = {"Landsat", "MODIS", "Aqua", "Riyadh", "Section", "Sections", "Fig", "Figs", "Table", "Tables", "Collection",
        "December", "June", "July", "August", "Vision", "Phase", "Epoch", "Level", "Tier", "Python", "Saudi",
        "Arabia", "Version", "Layer", "GED", "ASTER", "OLI", "TIRS", "TM", "ETM", "Metro", "Green", "Copernicus"}


def cited_works(text):
    pat = re.compile(r"([A-Z][\w\u00C0-\u017F'\-]+)(?: et al\.| and [A-Z][\w\u00C0-\u017F'\-]+)?(?:, | \()"
                     r"((?:19|20)\d{2})[a-z]?(?=[);,])")
    return {(m.group(1), m.group(2)) for m in pat.finditer(text) if m.group(1) not in STOP}


def reference_list(text, bib):
    cited, used = cited_works(text), []
    for f in bib:
        _, first = authors(f)
        sur = first.split(",")[0].strip()
        if (sur, f.get("year")) in cited or re.search(re.escape(sur) + r"[^()\d]{0,40}?\(?" + f.get("year", "x"), text):
            used.append(f)
    found = {(authors(f)[1].split(",")[0].strip(), f.get("year")) for f in used}
    last = {(a.split()[-1], y) for a, y in found}         # institutions: the pattern sees only the last word
    missing = sorted(c for c in cited if c not in found | last)
    used.sort(key=lambda f: (unicodedata.normalize("NFD", authors(f)[1]).encode("ascii", "ignore").lower(),
                             f.get("year", "")))
    return [format_ref(f) for f in used], missing


# ----------------------------------------------------------------------------- assembly
def clean_section(path):
    txt = open(ROOT / path, encoding="utf-8").read()
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    txt = re.sub(r"\$\$(.*?)\\tag\{(\w+)\}\s*\$\$", r"$$\1 \\qquad (\2)$$", txt, flags=re.S)
    body = re.sub(r"^#.*$", "", txt, flags=re.M).strip()
    if not body:
        txt = txt.rstrip() + "\n\nTODO: section not yet written.\n"
    return txt.strip()


TODO_RE = re.compile(r"\(TODO-ref\)|TODO:[^|\n]*|TODO(?: \([^)|]*\))?")


def mark_todo(block):
    """Wrap TODO text in a character style so that only it is highlighted in Word."""
    if block.startswith(("![", "$$")):
        return block
    return TODO_RE.sub(lambda m: f"[{m.group(0).rstrip()}]{{custom-style=\"TODO\"}}", block)


def table1_caption(blocks):
    """'Table 1. Text' paragraph before a pipe table -> pandoc caption after the table."""
    out, i = [], 0
    while i < len(blocks):
        m = re.match(r"^Table (\d+)\. (.*)$", blocks[i], flags=re.S)
        if m and i + 1 < len(blocks) and blocks[i + 1].lstrip().startswith("|"):
            out += [blocks[i + 1], f"Table: **Table {m.group(1)}.** {m.group(2).strip()}"]
            i += 2
            continue
        out.append(blocks[i])
        i += 1
    return out


REF = re.compile(r"\b(Figs?\.|Tables?) ((?:S?\d+[a-z]?)(?:(?:, | and )S?\d+[a-z]?)*)")


def refs_in(block):
    out = []
    for m in REF.finditer(block):
        kind = "Fig." if m.group(1).startswith("Fig") else "Table"
        for n in re.findall(r"S?\d+", m.group(2)):
            out.append(f"{kind} {n}")
    return out


def place(blocks, items):
    """Insert each main item after the first paragraph that cites it."""
    placed, out = set(), []
    for b in blocks:
        out.append(b)
        if b.startswith(("#", "|", "$$", "![", "Table:")):
            continue
        for lab in refs_in(b):
            if lab in items and lab not in placed:
                out.append(item_markdown(lab, *items[lab]))
                placed.add(lab)
                LOG.append(f"{lab}: after paragraph starting '{b[:70]}'")
    for lab, sec in M["default_figure_section"].items():
        if lab in items and lab not in placed:
            idx = next(i for i, b in enumerate(out) if b.startswith("# ") and b[2:].strip() == sec)
            nxt = next((i for i in range(idx + 1, len(out)) if out[i].startswith("# ")), len(out))
            out.insert(nxt, item_markdown(lab, *items[lab]))
            placed.add(lab)
            LOG.append(f"{lab}: end of section '{sec}' (not yet cited in the text)")
    rest = [lab for lab in items if lab not in placed]
    if rest:
        out.append("# Figures and tables not yet cited in the text")
        for lab in rest:
            out.append(item_markdown(lab, *items[lab]))
            LOG.append(f"{lab}: NOT CITED, appended at the end")
    return out


def build_main(caps):
    title = None
    blocks = []
    for sec in M["main_sections"]:
        txt = clean_section(sec)
        if title is None:
            first, txt = txt.split("\n", 1)
            title = first.lstrip("# ").strip()
        blocks += [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]
    blocks = [mark_todo(b) for b in table1_caption(blocks)]
    items = {k: v for k, v in caps.items() if not k.startswith(("Table S", "Fig. S"))}
    blocks = place(blocks, items)
    text = "\n\n".join(blocks)
    refs, missing = reference_list(text, parse_bib(ROOT / M["bib"]))
    blocks.append("# References")
    blocks += [f"::: {{custom-style=\"Reference\"}}\n{r}\n:::" for r in refs]
    if missing:
        blocks.append(mark_todo("TODO: references cited in the text but not in references.bib: "
                                + "; ".join(f"{a} ({y})" for a, y in missing) + "."))
    LOG.append(f"references listed: {len(refs)}; cited but missing from the bib: {missing}")
    return title, "\n\n".join(blocks)


def build_supp(caps, title):
    blocks = [f"Supplementary material for: {title}", "Muhammad Shahid Usman"]
    for sec in M["supp_sections"]:
        blocks += [b.strip() for b in re.split(r"\n\s*\n", clean_section(sec)) if b.strip()]
    blocks.append("# Supplementary tables and figure")
    for lab, (key, cap) in caps.items():
        if lab.startswith(("Table S", "Fig. S")):
            blocks.append(item_markdown(lab, key, cap))
            if lab in NOTES:
                blocks.append(NOTES[lab])
            LOG.append(f"{lab}: supplementary")
    blocks = [mark_todo(b) for b in blocks]
    refs, missing = reference_list("\n\n".join(blocks), parse_bib(ROOT / M["bib"]))
    if refs:
        blocks.append("# References")
        blocks += [f"::: {{custom-style=\"Reference\"}}\n{r}\n:::" for r in refs]
    LOG.append(f"supplementary references listed: {len(refs)}; cited but missing from the bib: {missing}")
    return "\n\n".join(blocks)


# ----------------------------------------------------------------------------- Word formatting
def set_font(style, name, size=None, bold=None, italic=None, color=True):
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color:
        style.font.color.rgb = RGBColor(0, 0, 0)


def reference_docx(path):
    pandoc = pypandoc.get_pandoc_path()
    subprocess.run([pandoc, "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(path)
    F, S = M["font"]["name"], M["font"]["size_pt"]
    st = {s.name: s for s in doc.styles}
    for name in ["Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Footnote Text",
                 "Image Caption", "Table Caption", "Caption", "Title", "Subtitle", "Author", "Abstract", "Date",
                 "Heading 1", "Heading 2", "Heading 3", "Heading 4", "Bibliography"]:
        if name in st:
            set_font(st[name], F, S)
    for name in ["Body Text", "First Paragraph"]:
        pf = st[name].paragraph_format
        pf.line_spacing = M["line_spacing"]
        pf.space_before, pf.space_after = Pt(0), Pt(6)
        pf.first_line_indent = None
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size, it in [("Heading 1", S, False), ("Heading 2", S, True), ("Heading 3", S, True)]:
        set_font(st[name], F, size, bold=name != "Heading 3", italic=it)
        st[name].paragraph_format.space_before = Pt(12)
        st[name].paragraph_format.space_after = Pt(6)
        st[name].paragraph_format.keep_with_next = True
    set_font(st["Title"], F, S, bold=True)
    st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ["Image Caption", "Table Caption"]:
        set_font(st[name], F, S - 2, italic=False)
        st[name].paragraph_format.space_before = Pt(4)
        st[name].paragraph_format.space_after = Pt(10)
        st[name].paragraph_format.line_spacing = 1.0
    st["Table Caption"].paragraph_format.keep_with_next = True
    if "Reference" not in st:
        st["Reference"] = doc.styles.add_style("Reference", 1)
        st["Reference"].base_style = st["Body Text"]
    ref = st["Reference"]
    set_font(ref, F, S)
    ref.paragraph_format.left_indent = Cm(0.75)
    ref.paragraph_format.first_line_indent = Cm(-0.75)
    ref.paragraph_format.line_spacing = 1.15
    ref.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    ref.paragraph_format.space_after = Pt(4)
    sec = doc.sections[0]
    P = M["page"]
    sec.page_width, sec.page_height = Cm(P["width_cm"]), Cm(P["height_cm"])
    sec.left_margin = sec.right_margin = Cm(P["margin_side_cm"])
    sec.top_margin = sec.bottom_margin = Cm(P["margin_top_cm"])
    doc.save(path)


def three_line_table(tbl, size):
    tblpr = tbl._tbl.tblPr
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, val in [("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                      ("insideH", "nil"), ("insideV", "nil")]:
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val == "single":
            e.set(qn("w:sz"), "8")
            e.set(qn("w:color"), "000000")
        borders.append(e)
    tblpr.append(borders)
    for i, row in enumerate(tbl.rows):
        for cell in row.cells:
            if i == 0:
                tcpr = cell._tc.get_or_add_tcPr()
                b = OxmlElement("w:tcBorders")
                bot = OxmlElement("w:bottom")
                bot.set(qn("w:val"), "single")
                bot.set(qn("w:sz"), "6")
                bot.set(qn("w:color"), "000000")
                b.append(bot)
                tcpr.append(b)
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), M["table_header_fill"])
                tcpr.append(shd)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(size)
                    if i == 0:
                        r.font.bold = True


def add_page_numbers(doc):
    for sec in doc.sections:
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = "1"
        r.append(t)
        fld.append(r)
        p._p.append(fld)


def postprocess(path, table_pt, line_numbers):
    doc = Document(path)
    for tbl in doc.tables:
        three_line_table(tbl, table_pt)
        short = len(tbl.rows) <= M["keep_table_rows"]
        for i, row in enumerate(tbl.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            if short and i < len(tbl.rows) - 1:                     # short tables stay on one page
                for c in row.cells:
                    for p in c.paragraphs:
                        p.paragraph_format.keep_with_next = True
        nxt = tbl._tbl.getnext()                                    # space between a table and the text below it
        if nxt is not None and nxt.tag == qn("w:p"):
            Paragraph(nxt, doc).paragraph_format.space_before = Pt(10)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
    if M["highlight_todo"]:
        paras = list(doc.paragraphs) + [p for t in doc.tables for row in t.rows for c in row.cells
                                        for p in c.paragraphs]
        for p in paras:
            for r in p.runs:
                if r.style is not None and r.style.name == "TODO":
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if line_numbers:
        for sec in doc.sections:
            ln = OxmlElement("w:lnNumType")
            ln.set(qn("w:countBy"), "1")
            ln.set(qn("w:restart"), "continuous")
            sectpr = sec._sectPr
            pgmar = sectpr.find(qn("w:pgMar"))
            (pgmar.addnext(ln) if pgmar is not None else sectpr.append(ln))
    add_page_numbers(doc)
    doc.save(path)


def typography(md):
    """Non-breaking space between a number and its unit; typographic apostrophes."""
    md = re.sub(r"(\d) (°C|km²|km\b|K\b|mm\b|m\b)", "\\1\u00a0\\2", md)
    return re.sub(r"(?<=[A-Za-z])'(?=s\b)", "\u2019", md)


def to_docx(md, out, ref, title=None):
    md = typography(md)
    args = [f"--reference-doc={ref}", f"--resource-path={FIG.as_posix()}"]
    if title:
        args.append(f"--metadata=title:{title}")
    pypandoc.convert_text(md, "docx", format="markdown-subscript-smart+tex_math_dollars", outputfile=str(out),
                          extra_args=args)


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    caps = read_captions()
    title, main_md = build_main(caps)
    supp_md = build_supp(caps, title)
    (BUILD / "main.md").write_text(main_md, encoding="utf-8")
    (BUILD / "supp.md").write_text(supp_md, encoding="utf-8")
    ref = BUILD / "reference.docx"
    reference_docx(ref)
    main_out, supp_out = OUT / M["main_docx"], OUT / M["supp_docx"]
    to_docx(main_md, main_out, ref, title=title)
    postprocess(main_out, M["font"]["table_size_pt"], M["line_numbers"])
    to_docx(supp_md, supp_out, ref, title=f"{M['supp_title']}")
    postprocess(supp_out, M["font"]["supp_table_size_pt"], False)
    for src, dst in ((main_out, M["copies"]["main"]), (supp_out, M["copies"]["supp"])):
        shutil.copyfile(src, ROOT / dst)
    (BUILD / "build_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("\n".join(LOG))
    print(f"wrote {main_out}\nwrote {supp_out}")


if __name__ == "__main__":
    main()
