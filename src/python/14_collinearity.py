"""
14_collinearity.py | Riyadh SUHI | Phase 5, task 5.2 (D-13 item 9, D-38)

Collinearity of the attribution predictors, reported only: every predictor is kept (required ones are
locked, D-13; tree models tolerate collinearity, but SHAP credit is shared among correlated predictors,
which the Results must state).

For each predictor table (attribution.predictor_out, both grids, every epoch present):
  - Spearman correlation matrix (long format)
  - variance inflation factor VIF_j = 1 / (1 - R2_j), R2_j from OLS of predictor j on all others
    (standardised). The four land-cover fractions sum to 1, so with all four the VIF is infinite; a
    second VIF set leaves out frac_barren (the reference class) and is the one to read.

Outputs: outputs/tables/T_collinearity.csv (VIF), T_collinearity_spearman.csv (pairs)
Run:  python src/python/14_collinearity.py [--root DIR]
Needs numpy, pandas, pyarrow, pyyaml.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))


def vif(X):
    Z = (X - X.mean(0)) / X.std(0)
    out = []
    for j in range(Z.shape[1]):
        o = np.delete(Z, j, axis=1)
        A = np.c_[np.ones(len(o)), o]
        b = np.linalg.lstsq(A, Z[:, j], rcond=None)[0]
        r2 = 1 - ((Z[:, j] - A @ b) ** 2).sum() / (Z[:, j] ** 2).sum()
        out.append(np.inf if r2 >= 1 - 1e-9 else 1 / (1 - r2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    at = CFG["attribution"]
    P = at["predictors"]
    vrows, crows = [], []
    for grid in ("landsat90", "modis1km"):
        for e in CFG["lulc"]["epochs"]:
            f = root / at["predictor_out"].format(grid=grid, epoch=e)
            if not f.exists():
                continue
            d = pd.read_parquet(f, columns=P)
            for setname, cols in (("all_predictors", P), ("without_frac_barren", [c for c in P if c != "frac_barren"])):
                for c, v in zip(cols, vif(d[cols].to_numpy(float))):
                    vrows.append(dict(grid=grid, epoch=e, set=setname, predictor=c, vif=v, n=len(d)))
            c = d.corr(method="spearman")
            for i, a in enumerate(P):
                for b in P[i + 1:]:
                    crows.append(dict(grid=grid, epoch=e, a=a, b=b, spearman=c.loc[a, b], abs=abs(c.loc[a, b])))
            print(f"{grid} {e}: n {len(d):,}")
    tab = root / CFG["paths"]["tables"]
    v = pd.DataFrame(vrows)
    v.to_csv(tab / "T_collinearity.csv", index=False)
    pd.DataFrame(crows).to_csv(tab / "T_collinearity_spearman.csv", index=False)
    pd.set_option("display.width", 200)
    print(v[v.set == "without_frac_barren"].pivot_table(index="predictor", columns=["grid", "epoch"], values="vif",
                                                        sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
