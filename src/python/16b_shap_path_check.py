"""
16b_shap_path_check.py | Riyadh SUHI | Phase 5 sensitivity (D-44)

Is a driver of the Landsat LST models partly a stand-in for the Landsat path? The summer median mixes the
dates of paths 165 and 166 only where both exist (suhi.reference_sensitivity.path_coverage_map, D-43), so
a spatial predictor such as the distance to the city centre can absorb the date difference between paths.

For each epoch two XGBoost models are fitted on all 90 m cells with the tuned hyperparameters of
T5_best_params.csv: "base" (the 12 predictors) and "path" (the same plus the shares of the cell seen by
path 165 and by path 166). Reported for both: 10 km spatial block CV (folds as in 15_models_cv.py, no
re-tuning) and SHAP shares on attribution.path_check.shap_n random cells, per predictor and per group,
with a block-bootstrap 95% CI. Both models run on the same device, so compare them with each other, not
with the GPU shares of T5_shap_importance.csv (these are given as a third column for reference).

Outputs: attribution.path_check.table, attribution.path_check.cv_table
Run:  python src/python/16b_shap_path_check.py [--root DIR] [--epochs 2013 ...]
Needs numpy, pandas, pyarrow, rasterio, scikit-learn, xgboost, pyyaml.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
import yaml
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
SEED = CFG["project"]["seed"]
PATHS = ["seen_path165", "seen_path166"]


def path_shares(root, d):
    """Share of each 90 m cell's valid 30 m pixels seen by path 165 and by path 166."""
    at = CFG["attribution"]
    with rasterio.open(root / CFG["suhi"]["reference_sensitivity"]["path_coverage_map"]) as r:
        c, tr = r.read(1), r.transform
    k = at["grid_landsat_m"] // CFG["landsat"]["scale_m"]
    h, w = (c.shape[0] // k + 1) * k, (c.shape[1] // k + 1) * k
    z = np.zeros((h, w), np.uint8)
    z[:c.shape[0], :c.shape[1]] = c

    def s(m):
        return m.reshape(h // k, k, w // k, k).sum((1, 3)).astype(float)
    n = np.maximum(s(z > 0), 1)
    col = np.floor((d.x.to_numpy() - tr.c) / at["grid_landsat_m"]).astype(int)
    row = np.floor((tr.f - d.y.to_numpy()) / at["grid_landsat_m"]).astype(int)
    return (s(z >= 2) / n)[row, col], (s((z == 1) | (z == 2)) / n)[row, col]


def main():
    at = CFG["attribution"]
    pc = at["path_check"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--epochs", type=int, nargs="*", default=CFG["lulc"]["epochs"])
    a = ap.parse_args()
    root = Path(a.root)
    tab = root / CFG["paths"]["tables"]
    P, groups = at["predictors"], dict(at["shap_groups"], path=PATHS)
    blk = f"block_{at['cv_block_m'] // 1000}km"
    best = pd.read_csv(tab / "T5_best_params.csv")
    ref = pd.read_csv(tab / "T5_shap_importance.csv")
    ref = ref[ref.model == "xgboost"].set_index(["dataset", "feature"]).share

    for e in a.epochs:
        t0 = time.time()
        ds = f"landsat90_{e}"
        d = pd.read_parquet(root / at["predictor_out"].format(grid="landsat90", epoch=e))
        d[PATHS[0]], d[PATHS[1]] = path_shares(root, d)
        par = json.loads(best[(best.dataset == ds) & (best.model == "xgboost")].params.iloc[0])
        y, g = d["lst_C"].to_numpy(float), d[blk].to_numpy()
        rng = np.random.default_rng(SEED)
        pick = np.sort(rng.choice(len(d), size=min(pc["shap_n"], len(d)), replace=False))
        u, inv = np.unique(g[pick], return_inverse=True)
        W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=at["bootstrap_reps"])
        imp, cv = [], []
        for name, cols in (("base", P), ("path", P + PATHS)):
            X = d[cols].to_numpy(np.float32)

            def new():
                return xgb.XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", device=pc["device"], **par)
            for k, (tr, te) in enumerate(GroupKFold(n_splits=at["cv_folds"], shuffle=True, random_state=SEED).split(X, y, g)):
                pr = new().fit(X[tr], y[tr]).predict(X[te])
                cv.append(dict(dataset=ds, model=name, fold=k, r2=r2_score(y[te], pr),
                               rmse=float(np.sqrt(mean_squared_error(y[te], pr)))))
            S = new().fit(X, y).get_booster().predict(xgb.DMatrix(X[pick]), pred_contribs=True)[:, :-1]
            G = {q: S[:, [cols.index(c) for c in m if c in cols]].sum(1) for q, m in groups.items() if set(m) & set(cols)}
            for kind, names, A in (("predictor", cols, np.abs(S)),
                                   ("group", [f"group:{q}" for q in G], np.abs(np.column_stack(list(G.values()))))):
                B = np.vstack([np.bincount(inv, weights=A[:, j], minlength=len(u)) for j in range(A.shape[1])])
                bt = W @ B.T
                bt = bt / bt.sum(1, keepdims=True)
                sh = A.mean(0) / A.mean(0).sum()
                for j, nm in enumerate(names):
                    imp.append(dict(dataset=ds, model=name, kind=kind, feature=nm, mean_abs_shap=A[:, j].mean(),
                                    share=sh[j], ci_low=np.percentile(bt[:, j], 2.5), ci_high=np.percentile(bt[:, j], 97.5),
                                    share_published=ref.get((ds, nm), np.nan)))
            q = pd.DataFrame(cv)
            print(f"{ds} {name}: R2 {q[q.model == name].r2.mean():.3f}, {time.time() - t0:.0f} s", flush=True)
        for rows, key in ((imp, "table"), (cv, "cv_table")):
            f, n = root / pc[key], pd.DataFrame(rows)
            if f.exists():
                o = pd.read_csv(f)
                n = pd.concat([o[o.dataset != ds], n], ignore_index=True)
            n.sort_values("dataset", kind="stable").to_csv(f, index=False)


if __name__ == "__main__":
    main()
