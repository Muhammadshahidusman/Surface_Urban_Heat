"""
15_models_cv.py | Riyadh SUHI | Phase 5, task 5.3 (D-13, D-32, D-38, D-40)

Experiment: how well land cover, surface properties and location explain summer LST, per epoch and
for MODIS day and night. Purpose is attribution (SHAP in 16_shap.py), so the CV score checks that the
models generalise to unseen areas before their explanations are read; it is not a deployment test.

Datasets
  landsat90_<epoch>       target lst_C          (all 90 m cells of the epoch)
  modis1km_<epoch>_day    target modis_day_C    (all cells; attribution.modis_epochs)
  modis1km_<epoch>_night  target modis_night_C
Rows per model (attribution.sample_size, D-40): XGBoost, OLS and mean on all cells; Random Forest on a
random sample of 100,000 landsat90 cells (seed 42; CPU and memory limit). MODIS: all cells for all models.

Split (leakage audit). Rows are grid cells; neighbouring cells are near-duplicates, so a random split
would leak. Folds are assigned to whole blocks (attribution.cv_block_m = 10 km, D-40: the out-of-fold
residual range was 9.25 km) with GroupKFold(cv_folds, shuffled, seed 42) on the full dataset; every
model, including the Random Forest sample, uses the same block-to-fold assignment, so no block is in
both train and test for any model. Hyperparameters are tuned only inside each outer training set (inner
GroupKFold on the same blocks). No preprocessing is fitted outside the training rows (trees need none;
OLS scales inside a Pipeline). No target-derived feature. Remaining leak: cells on a block edge touch
training cells across the edge; the median test-to-train distance per fold is reported.

Models: mean (null) and OLS baselines; XGBoost (GPU, attribution.xgb_device) and Random Forest tuned on
attribution.grid_xgb / grid_rf.
Metrics: R2 (share of LST variance explained, the attribution question), RMSE and MAE in C; mean and sd
over outer folds.
Comparison: the same outer CV with 5 km blocks (cv_block_sensitivity_m), hyperparameters as chosen at
10 km (no re-tuning): a less conservative score.
Block check (D-32): semivariogram of out-of-fold XGBoost residuals (landsat90); practical range = first
lag where the semivariance reaches 95% of its plateau (mean of the last 5 km of lags).
Final models: tuned by GroupKFold on all rows of the model, refitted, saved for SHAP.

Outputs: outputs/tables/T5_model_performance.csv, T5_cv_folds.csv, T5_residual_variogram.csv,
         T5_best_params.csv; attribution.models_dir/<dataset>_<model>.joblib, <dataset>_rows_<model>.npy
         (row indices into the predictor table); outputs/qc/15_run_meta.json
Run:  python src/python/15_models_cv.py [--root DIR] [--datasets landsat90_2013 ...] [--quick]
      --quick: 2 outer folds, one hyperparameter set, 20,000 rows (code test only, never reported)
Needs numpy, pandas, pyarrow, scikit-learn, xgboost (CUDA build matching the driver), scipy, joblib, pyyaml.
"""
import argparse
import itertools
import json
import platform
import random
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from scipy.spatial import cKDTree
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
SEED = CFG["project"]["seed"]
DEVICE = CFG["attribution"]["xgb_device"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def check_gpu():
    """Stop if XGBoost would silently fall back to the CPU."""
    if DEVICE == "cpu":
        return
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        XGBRegressor(n_estimators=2, device=DEVICE, tree_method="hist").fit(np.random.rand(64, 3), np.random.rand(64))
    bad = [str(x.message) for x in w if "GPU" in str(x.message)]
    if bad:
        raise SystemExit(f"XGBoost cannot use device={DEVICE}: {bad[0][:160]}")


def make(model, params):
    if model == "random_forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    if model == "xgboost":
        return XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", device=DEVICE, **params)
    if model == "ols":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model == "mean":
        return DummyRegressor()
    raise ValueError(model)


def grid(model, quick):
    g = CFG["attribution"]["grid_rf" if model == "random_forest" else "grid_xgb"]
    combos = [dict(zip(g, v)) for v in itertools.product(*g.values())]
    return combos[:1] if quick else combos


def tune(model, X, y, groups, n_folds, quick):
    """Hyperparameters by inner spatial-block CV (mean RMSE); only training rows are seen."""
    if model in ("ols", "mean"):
        return {}
    combos = grid(model, quick)
    if len(combos) == 1:
        return combos[0]
    gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    best, best_rmse = None, np.inf
    for p in combos:
        rm = []
        for tr, va in gkf.split(X, y, groups):
            m = make(model, p).fit(X[tr], y[tr])
            rm.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
        if np.mean(rm) < best_rmse:
            best, best_rmse = p, np.mean(rm)
    return best


def variogram(xy, r, max_d, step, n_pts):
    rng = np.random.default_rng(SEED)
    k = rng.choice(len(r), size=min(n_pts, len(r)), replace=False)
    xy, r = xy[k], r[k]
    i, j = np.triu_indices(len(r), k=1)
    d = np.hypot(*(xy[i] - xy[j]).T)
    sv = 0.5 * (r[i] - r[j]) ** 2
    edges = np.arange(0, max_d + step, step)
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    g = np.bincount(b[ok], weights=sv[ok], minlength=len(edges) - 1)
    n = np.bincount(b[ok], minlength=len(edges) - 1)
    lag = (edges[:-1] + edges[1:]) / 2
    gam = g / np.maximum(n, 1)
    plateau = gam[lag >= max_d - 5000].mean()
    reach = np.nonzero(gam >= 0.95 * plateau)[0]
    return pd.DataFrame(dict(lag_m=lag, semivariance=gam, pairs=n)), (lag[reach[0]] if reach.size else np.nan), plateau


def main():
    at = CFG["attribution"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    set_seed(SEED)
    check_gpu()
    P = at["predictors"]
    n_outer = 2 if a.quick else at["cv_folds"]
    models = ["mean", "ols"] + at["models"]
    blk_main = f"block_{at['cv_block_m'] // 1000}km"
    blk_cmp = f"block_{at['cv_block_sensitivity_m'] // 1000}km"

    ds = []
    for e in CFG["lulc"]["epochs"]:
        ds.append((f"landsat90_{e}", "landsat90", e, "lst_C"))
        if e in at["modis_epochs"]:
            ds += [(f"modis1km_{e}_day", "modis1km", e, "modis_day_C"),
                   (f"modis1km_{e}_night", "modis1km", e, "modis_night_C")]
    if a.datasets:
        ds = [d for d in ds if d[0] in a.datasets]

    mdir = root / at["models_dir"]
    mdir.mkdir(parents=True, exist_ok=True)
    perf, folds, vrows, prow, manifest = [], [], [], [], {}
    for name, grid_name, e, target in ds:
        f = root / at["predictor_out"].format(grid=grid_name, epoch=e)
        if not f.exists():
            print("missing", f)
            continue
        t0 = time.time()
        d = pd.read_parquet(f)
        if a.quick:
            d = d.sample(n=min(20000, len(d)), random_state=SEED).reset_index(drop=True)
        X, y, xy = d[P].to_numpy(np.float32), d[target].to_numpy(float), d[["x", "y"]].to_numpy(float)
        rng = np.random.default_rng(SEED)
        rows = {}
        for m in models:
            s = at["sample_size"][m] if grid_name == "landsat90" else "all"
            rows[m] = (np.arange(len(d)) if s == "all" or s >= len(d)
                       else np.sort(rng.choice(len(d), size=s, replace=False)))
            if m in at["models"]:
                np.save(mdir / f"{name}_rows_{m}.npy", rows[m])
        print(f"{name}: n {len(d):,} (RF {len(rows['random_forest']):,}), blocks "
              f"{d[blk_main].nunique()} ({blk_main}), {d[blk_cmp].nunique()} ({blk_cmp})")
        manifest[name] = {"n": len(d), "target": target, "rows": {m: len(r) for m, r in rows.items()}}

        best = {}
        for blk in (blk_main, blk_cmp):
            groups = d[blk].to_numpy()
            fold_of = np.empty(len(d), int)
            for k, (_, te) in enumerate(GroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)
                                        .split(X, y, groups)):
                fold_of[te] = k
            oof = {m: np.full(len(y), np.nan) for m in models}
            man = []
            for k in range(n_outer):
                tr_all, te_all = np.nonzero(fold_of != k)[0], np.nonzero(fold_of == k)[0]
                assert not set(groups[tr_all]) & set(groups[te_all]), "block in both train and test"
                dist = cKDTree(xy[tr_all]).query(xy[te_all])[0]
                man.append(dict(fold=k, n_train=len(tr_all), n_test=len(te_all),
                                blocks_test=len(set(groups[te_all])),
                                test_to_train_m_median=float(np.median(dist)),
                                test_to_train_m_min=float(dist.min())))
                for m in models:
                    r = rows[m]
                    tr, te = r[fold_of[r] != k], r[fold_of[r] == k]
                    if blk == blk_main:
                        p = tune(m, X[tr], y[tr], groups[tr], at["inner_folds"], a.quick)
                    else:
                        p = best.get(m, {})          # comparison: 10 km choice, no re-tuning
                    pr = make(m, p).fit(X[tr], y[tr]).predict(X[te])
                    oof[m][te] = pr
                    folds.append(dict(dataset=name, block=blk, model=m, params=json.dumps(p), n_train_model=len(tr),
                                      n_test_model=len(te), r2=r2_score(y[te], pr),
                                      rmse=np.sqrt(mean_squared_error(y[te], pr)),
                                      mae=mean_absolute_error(y[te], pr), **man[-1]))
                print(f"  {blk} fold {k + 1}/{n_outer} done, {time.time() - t0:.0f} s")
            manifest[name][blk] = man
            if blk == blk_main:
                g_all = d[blk_main].to_numpy()
                for m in models:
                    r = rows[m]
                    best[m] = tune(m, X[r], y[r], g_all[r], at["inner_folds"] if not a.quick else 2, a.quick)
                    prow.append(dict(dataset=name, model=m, params=json.dumps(best[m]), n_rows=len(r)))
                    if m in at["models"]:
                        joblib.dump(make(m, best[m]).fit(X[r], y[r]), mdir / f"{name}_{m}.joblib")
                if grid_name == "landsat90":
                    res = y - oof["xgboost"]
                    vg, rng_m, _ = variogram(xy, res, at["residual_variogram_max_m"],
                                             at["residual_variogram_step_m"], at["residual_variogram_points"])
                    vg.insert(0, "dataset", name)
                    vrows.append(vg)
                    manifest[name]["residual_range_m"] = float(rng_m)
                    print(f"  OOF XGBoost residual practical range {rng_m:,.0f} m (block {at['cv_block_m']:,} m)")
        fd = pd.DataFrame([r for r in folds if r["dataset"] == name])
        for (blk, m), g in fd.groupby(["block", "model"], sort=False):
            perf.append(dict(dataset=name, grid=grid_name, epoch=e, target=target, block=blk, model=m,
                             n_rows=len(rows[m]), r2_mean=g.r2.mean(), r2_sd=g.r2.std(), rmse_mean=g.rmse.mean(),
                             rmse_sd=g.rmse.std(), mae_mean=g.mae.mean(), mae_sd=g.mae.std(), folds=len(g)))
        print(pd.DataFrame([p for p in perf if p["dataset"] == name])[["block", "model", "r2_mean", "r2_sd",
              "rmse_mean", "rmse_sd"]].round(3).to_string(index=False), f"\n  {time.time() - t0:.0f} s", flush=True)

    if a.quick:
        print("quick run: nothing written to the tables")
        return
    tab = root / CFG["paths"]["tables"]

    def save(df, fname, key="dataset"):
        fo = tab / fname
        if fo.exists() and a.datasets:
            old = pd.read_csv(fo)
            df = pd.concat([old[~old[key].isin(df[key].unique())], df], ignore_index=True)
        df.to_csv(fo, index=False)

    save(pd.DataFrame(perf), "T5_model_performance.csv")
    save(pd.DataFrame(folds), "T5_cv_folds.csv")
    save(pd.DataFrame(prow), "T5_best_params.csv")
    if vrows:
        save(pd.concat(vrows), "T5_residual_variogram.csv")
    qc = root / "outputs" / "qc"
    qc.mkdir(parents=True, exist_ok=True)
    meta = dict(config=at, seed=SEED, versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                xgboost=xgboost.__version__, numpy=np.__version__, pandas=pd.__version__), datasets=manifest)
    fm = qc / "15_run_meta.json"
    if fm.exists() and a.datasets:
        old = json.loads(fm.read_text(encoding="utf-8"))
        old["datasets"].update(manifest)
        old.update({k: v for k, v in meta.items() if k != "datasets"})
        meta = old
    fm.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
