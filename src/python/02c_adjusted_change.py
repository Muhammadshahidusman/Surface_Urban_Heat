"""
02c_adjusted_change.py | Riyadh SUHI | Phase 2

Change of the error-adjusted class areas between the two validated epochs (2013 and 2025) with a 95% CI.
The two reference samples were drawn independently, one per map, so the variances of the two areas add:
CI(change) = sqrt(CI_start^2 + CI_end^2).

Input:   T3_areas.csv (02_accuracy_area.py), T3_areas_tc.csv (mapped areas after the consistency rule)
Output:  T3_adjusted_change.csv (paths.tables)
Run:     python src/python/02c_adjusted_change.py [--root DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE.parents[2])
    root = Path(ap.parse_args().root)
    cfg = yaml.safe_load(open(root / "src/config.yaml", encoding="utf-8"))
    tab = root / cfg["paths"]["tables"]
    a, tc = pd.read_csv(tab / "T3_areas.csv"), pd.read_csv(tab / "T3_areas_tc.csv")
    v = a[a.validated]
    y0, y1 = sorted(v.year.unique())[0], sorted(v.year.unique())[-1]
    rows = []
    for c in v.class_name.unique():
        s, e = (v[(v.year == y) & (v.class_name == c)].iloc[0] for y in (y0, y1))
        m = [tc[(tc.year == y) & (tc.class_name == c)].mapped_km2_tc.iloc[0] for y in (y0, y1)]
        rows.append(dict(start=y0, end=y1, class_name=c, adjusted_change_km2=e.adjusted_km2 - s.adjusted_km2,
                         ci95_km2=np.hypot(s.adjusted_ci95_km2, e.adjusted_ci95_km2),
                         mapped_change_km2=e.mapped_km2 - s.mapped_km2, mapped_change_tc_km2=m[1] - m[0]))
    out = pd.DataFrame(rows)
    out["ci_excludes_zero"] = out.adjusted_change_km2.abs() > out.ci95_km2
    out.to_csv(tab / "T3_adjusted_change.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
