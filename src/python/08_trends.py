"""
08_trends.py | Riyadh SUHI | Phase 4, task 4.3 (D-13 items 4-5, D-24, D-25, D-33)

Original Mann-Kendall test and Sen's slope on annual summer series (locked: trend.variant = original).

Series
  Lead (relative, D-25):
    landsat_suhi_all, landsat_suhi_core       T_suhi_series.csv, 1989-2025
    modis_day_suhi, modis_night_suhi          T_suhi_series.csv, 2003-2025
    zone_share_<zone>                         T_zone_areas.csv share_pct (six zones, D-33)
  Absolute:
    landsat_mean_lst                          T_zone_areas.csv lst_mean_C (AOI mean, n_valid >= 2)
    modis_day_mean_lst, modis_night_mean_lst  data/interim/LST_MODIS/06_modis_summer_means.csv

Variants (column `variant`)
  base                 all available years
  excl_2003_2010       without trend.sensitivity_exclude_years
  l89_only             Landsat 8/9 years only (trend.l89_only_years): sensor-step sensitivity
  modis_to_2021        MODIS series ending trend.modis_drift_end_year: Aqua orbit drift
  fixed_map_<E>        SUHI with the corrected map of epoch E in every year (07_suhi_series.py --fixed-epoch E)
  harmonised           Landsat absolute LST with trend.l5_harmonise_offset_C subtracted in 1989-2002
                       (a constant offset cancels in SUHI and in the normalised zones, so it is applied
                       to absolute LST only)
  doy_adjusted[_harm]  Landsat absolute LST after removing the linear effect of mean scene day of year
                       (D-25); doy_year_coef_per_decade gives the year coefficient of OLS LST ~ year + DOY
  window_2003_2025     Landsat absolute LST on the MODIS years, for comparison with MODIS

Sen's slope uses the actual years as x (correct when years are excluded); its 95% CI follows Gilbert
(1987) with the tie-corrected variance of S. Slopes are per trend.slope_unit_years (a decade).
lag1_acf is the lag-1 autocorrelation of the Sen-detrended series: a diagnostic only (original MK kept).

Outputs: outputs/tables/T4_trends.csv, outputs/tables/T4_scene_doy.csv
Run:  python src/python/08_trends.py [--root DIR]
Needs numpy, pandas, scipy, pymannkendall, pyyaml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pymannkendall as pmk
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))


def sen_ci(x, y, var_s, alpha):
    i, j = np.triu_indices(len(x), k=1)
    dx = x[j] - x[i]
    d = np.sort((y[j] - y[i])[dx != 0] / dx[dx != 0])
    n = d.size
    c = stats.norm.ppf(1 - alpha / 2) * np.sqrt(var_s)
    lo = int(np.clip(round((n - c) / 2), 1, n)) - 1
    hi = int(np.clip(round((n + c) / 2) + 1, 1, n)) - 1
    return np.median(d), d[lo], d[hi]


def trend_row(series, variant, years, values, alpha, unit, extra=None):
    s = pd.Series(np.asarray(values, float), index=np.asarray(years, int)).dropna().sort_index()
    x, y = s.index.values.astype(float), s.values
    r = pmk.original_test(y, alpha=alpha)
    slope, lo, hi = sen_ci(x, y, r.var_s, alpha)
    resid = y - (np.median(y - slope * x) + slope * x)
    acf1 = np.corrcoef(resid[:-1], resid[1:])[0, 1] if len(resid) > 2 else np.nan
    row = dict(series=series, variant=variant, start=int(x[0]), end=int(x[-1]), n=len(x),
               mean=y.mean(), tau=r.Tau, s=r.s, z=r.z, p=r.p, significant=bool(r.p < alpha),
               trend=r.trend, sen_slope_per_decade=slope * unit, ci95_low=lo * unit, ci95_high=hi * unit,
               lag1_acf=acf1, years_used=" ".join(str(int(v)) for v in x))
    row.update(extra or {})
    return row


def main():
    tr, ls, su = CFG["trend"], CFG["lst"], CFG["suhi"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    a = ap.parse_args()
    root = Path(a.root)
    tab = root / CFG["paths"]["tables"]
    alpha, unit = tr["alpha"], tr["slope_unit_years"]
    excl = set(tr["sensitivity_exclude_years"])
    l89 = tr["l89_only_years"]
    mend = tr["modis_drift_end_year"]

    suhi = pd.read_csv(tab / "T_suhi_series.csv").set_index("year")
    zones = pd.read_csv(tab / "T_zone_areas.csv")
    modis = pd.read_csv(root / CFG["modis"]["dir"] / "06_modis_summer_means.csv").set_index("year")

    # mean scene day of year per summer, weighted by clear pixels (D-25)
    sc = pd.read_csv(root / tr["scene_table"], parse_dates=["date"])
    sc["doy"] = sc["date"].dt.day_of_year
    w = tr["scene_doy_weight"]
    doy = sc.groupby("year").apply(lambda g: np.average(g["doy"], weights=g[w]), include_groups=False)
    doy = doy.rename("mean_scene_doy")
    doy.to_frame().join(sc.groupby("year").size().rename("n_scenes")).to_csv(tab / "T4_scene_doy.csv")

    rows = []

    def add(series, variant, sr, extra=None):
        rows.append(trend_row(series, variant, sr.index, sr.values, alpha, unit, extra))

    def std_variants(series, sr, landsat):
        add(series, "base", sr)
        add(series, "excl_2003_2010", sr[~sr.index.isin(excl)])
        if landsat:
            add(series, "l89_only", sr[(sr.index >= l89[0]) & (sr.index <= l89[1])])
        else:
            add(series, "modis_to_2021", sr[sr.index <= mend])

    # lead series: SUHI
    for tag in ("all", "core"):
        std_variants(f"landsat_suhi_{tag}", suhi[f"landsat_suhi_C_{tag}"], True)
    for part in ("day", "night"):
        std_variants(f"modis_{part}_suhi", suhi[f"modis_{part}_suhi_C"].dropna(), False)
    for e in su["fixed_map_sensitivity_epochs"]:
        fx = pd.read_csv(tab / f"T_suhi_series_fixed{e}.csv").set_index("year")
        for tag in ("all", "core"):
            add(f"landsat_suhi_{tag}", f"fixed_map_{e}", fx[f"landsat_suhi_C_{tag}"])
            add(f"landsat_suhi_{tag}", f"fixed_map_{e}_excl_2003_2010",
                fx[f"landsat_suhi_C_{tag}"][~fx.index.isin(excl)])
        for part in ("day", "night"):
            add(f"modis_{part}_suhi", f"fixed_map_{e}", fx[f"modis_{part}_suhi_C"].dropna())
            add(f"modis_{part}_suhi", f"fixed_map_{e}_to_2021",
                fx[f"modis_{part}_suhi_C"].dropna().loc[:mend])

    # lead series: zone shares
    for nm, g in zones.groupby("zone_name", sort=False):
        sr = g.set_index("year")["share_pct"]
        add(f"zone_share_{nm}", "base", sr)
        add(f"zone_share_{nm}", "excl_2003_2010", sr[~sr.index.isin(excl)])

    # absolute Landsat mean LST
    lst = zones.drop_duplicates("year").set_index("year")["lst_mean_C"]
    h0, h1 = tr["l5_harmonise_years"]
    harm = lst - np.where((lst.index >= h0) & (lst.index <= h1), tr["l5_harmonise_offset_C"], 0.0)
    for lab, sr in (("", lst), ("_harm", harm)):
        if lab:
            add("landsat_mean_lst", "harmonised", sr)
            add("landsat_mean_lst", "harmonised_excl_2003_2010", sr[~sr.index.isin(excl)])
        else:
            std_variants("landsat_mean_lst", sr, True)
        for win, keep in (("", sr.index >= 0), ("_2003_2025", sr.index >= 2003)):
            d = pd.DataFrame({"lst": sr, "doy": doy}).loc[keep].dropna()
            b_doy = np.polyfit(d["doy"], d["lst"], 1)[0]
            ols = np.linalg.lstsq(np.c_[np.ones(len(d)), d.index.values, d["doy"]], d["lst"].values, rcond=None)[0]
            add("landsat_mean_lst", f"doy_adjusted{lab}{win}", d["lst"] - b_doy * (d["doy"] - d["doy"].mean()),
                dict(doy_coef_C_per_day=b_doy, doy_year_coef_per_decade=ols[1] * unit))
    add("landsat_mean_lst", "window_2003_2025", lst.loc[2003:])

    # absolute MODIS AOI means
    for part in ("day", "night"):
        std_variants(f"modis_{part}_mean_lst", modis[f"{part}_mean_C"], False)

    t = pd.DataFrame(rows)
    t.to_csv(tab / "T4_trends.csv", index=False)
    pd.set_option("display.width", 220)
    print(t[["series", "variant", "start", "end", "n", "tau", "p", "sen_slope_per_decade", "ci95_low",
             "ci95_high", "lag1_acf"]].round(3).to_string(index=False))
    print("wrote", tab / "T4_trends.csv")


if __name__ == "__main__":
    main()
