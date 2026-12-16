"""
16_shap.py | Riyadh SUHI | Phase 5, tasks 5.4-5.5 (D-13 items 7-8, D-40, D-41)

SHAP explanation of the final models from 15_models_cv.py.

XGBoost (main model, GPU): exact TreeSHAP values for every cell of the dataset
  (booster.predict(pred_contribs=True)); interaction values for attribution.shap_interaction_n cells.
Random Forest (check model, CPU): TreeSHAP (shap.TreeExplainer) for attribution.shap_rf_n cells of its
  training rows; Spearman correlation of the two importance rankings.

5.4 Outputs
  T5_shap_importance.csv   mean |SHAP| per predictor and per group (attribution.shap_groups; group SHAP =
                           sum of its members' SHAP per cell, so credit shared among collinear predictors
                           is pooled), share of the total, 95% block-bootstrap CI of the share
  T5_shap_interactions.csv mean |interaction| per predictor pair (XGBoost)
  T5_shap_thresholds.csv   for attribution.threshold_predictors: (a) zero crossing = predictor value where
                           the binned mean SHAP changes sign and holds the new sign for threshold_hold_bins
                           bins on each side (fewer at the ends of the curve); raw crossings also listed; the
                           first with a 95% block-bootstrap CI, crossing_robust if found in >=
                           threshold_min_boot_share of replicates, single_threshold if only one crossing.
                           Continuous predictors: quantile bins of non-zero values, count-weighted running
                           mean over threshold_smooth_bins non-zero bins (the exact-zero bin is its own bin
                           and is never smoothed). Discrete predictors (fractions at 90 m are multiples of
                           1/9 of the valid 30 m pixels): one bin per value, no smoothing; (b) breakpoint of a
                           two-segment linear fit to the binned curve (grid search), with CI; plus the number
                           of cells above the threshold (thin support warning)
  T5_shap_dependence.csv   binned dependence curves (value, mean SHAP, n) for every predictor: data for figures
  outputs/maps/shap_<dataset>.tif   90 m (landsat90) or 1 km (MODIS) rasters, one band per predictor and group
5.5 Outputs
  T_shap_change.csv        importance shares by dataset; differences between epochs (landsat90) and between
                           day and night (MODIS, same epoch) with 95% block-bootstrap CIs; plus the epoch
                           comparison repeated on the cells present in all four landsat90 tables (1989 loses
                           19.9% of cells, D-39)

Bootstrap: resample the 10 km blocks (attribution.cv_block_m) with replacement, attribution.bootstrap_reps
times, seed 42. SHAP explains the fitted model on the data it was trained on (attribution, not prediction).
Run:  python src/python/16_shap.py [--root DIR] [--datasets ...] [--skip-rf]
Needs numpy, pandas, pyarrow, xgboost (CUDA), shap, scipy, rasterio, joblib, pyyaml.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
import shap
import xgboost as xgb
import yaml
from rasterio.transform import from_origin
from scipy import stats

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
SEED = CFG["project"]["seed"]


def block_boot_idx(blocks, reps, rng):
    """Weights per block for each bootstrap replicate (multinomial resampling of blocks)."""
    u, inv = np.unique(blocks, return_inverse=True)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=reps)      # (reps, n_blocks)
    return inv, W


def binned_curve(v, s, n_bins, min_n):
    """Bins: one for exact zeros (if present), quantile bins of non-zero values."""
    nz = v != 0
    b = np.full(len(v), -1)
    uq = np.unique(np.round(v[nz], 6))
    if 0 < len(uq) <= n_bins:                  # discrete predictor (fractions at 90 m: multiples of 1/9)
        b[nz] = np.searchsorted(uq, np.round(v[nz], 6))
        nb = len(uq)
    else:
        k = min(n_bins, int(nz.sum()) // min_n)   # fewer bins when few cells are non-zero, so each keeps >= min_n
        edges = np.unique(np.quantile(v[nz], np.linspace(0, 1, k + 1))) if k >= 1 else np.array([])
        if edges.size > 1:
            b[nz] = np.clip(np.searchsorted(edges, v[nz], side="right") - 1, 0, len(edges) - 2)
        nb = max(len(edges) - 1, 0)
    if (~nz).sum() >= min_n:
        b[~nz] = nb
        nb += 1
    return b, nb


def curve_from_sums(sv, ss, sn, min_n):
    ok = sn >= min_n
    return sv[ok] / sn[ok], ss[ok] / sn[ok], sn[ok]


def smooth(x, m, n, k):
    """Count-weighted running mean over k bins (k odd) of the non-zero bins only. The exact-zero bin keeps
    its own mean and never enters a neighbour's window: it usually holds most cells (e.g. no vegetation)
    and would otherwise drag the curve over the first non-zero bins."""
    out = m.astype(float).copy()
    nz = np.flatnonzero(x != 0)
    mz, nzc = m[nz], n[nz]
    h = k // 2
    out[nz] = [np.average(mz[max(0, i - h):i + h + 1], weights=nzc[max(0, i - h):i + h + 1]) for i in range(len(nz))]
    return out


def crossings(x, m, n=None, k=1, hold=1):
    """Values where the (smoothed) binned mean SHAP changes sign and keeps the new sign for `hold` bins on
    each side (fewer where the curve ends); linear interpolation between the two bins."""
    o = np.argsort(x)
    x, m = x[o], m[o]
    if n is not None and k > 1:
        m = smooth(x, m, n[o], k)
    sg = np.sign(m)
    out = []
    for i in range(len(m) - 1):
        if sg[i] != sg[i + 1] and sg[i] != 0:
            lo, hi = sg[max(0, i - hold + 1):i + 1], sg[i + 1:i + 1 + hold]
            if (lo == sg[i]).all() and (hi == sg[i + 1]).all():
                out.append(x[i] - m[i] * (x[i + 1] - x[i]) / (m[i + 1] - m[i]))
    return out


def breakpoint(x, m, w):
    o = np.argsort(x)
    x, m, w = x[o], m[o], w[o]
    best, bx = np.inf, np.nan
    for k in range(2, len(x) - 2):
        bp = x[k]
        A = np.c_[np.ones_like(x), x, np.maximum(x - bp, 0)]
        coef, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], m * np.sqrt(w), rcond=None)
        r = ((A @ coef - m) ** 2 * w).sum()
        if r < best:
            best, bx = r, bp
    return bx


def main():
    at = CFG["attribution"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--skip-rf", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(SEED)
    P = at["predictors"]
    groups = at["shap_groups"]
    blk = f"block_{at['cv_block_m'] // 1000}km"
    mdir = root / at["models_dir"]
    tab, maps = root / CFG["paths"]["tables"], root / CFG["paths"]["maps"]
    maps.mkdir(parents=True, exist_ok=True)
    with rasterio.open(root / CFG["lulc"]["analysis_map"].format(tag="E4_2025")) as r:
        tr30, crs = r.transform, r.crs

    ds = []
    for e in CFG["lulc"]["epochs"]:
        ds.append((f"landsat90_{e}", "landsat90", e, "lst_C"))
        if e in at["modis_epochs"]:
            ds += [(f"modis1km_{e}_day", "modis1km", e, "modis_day_C"), (f"modis1km_{e}_night", "modis1km", e, "modis_night_C")]
    if a.datasets:
        ds = [d for d in ds if d[0] in a.datasets]

    imp, inter, thr, dep, share_boot, cell_sets = [], [], [], [], {}, {}
    for name, grid_name, e, target in ds:
        fm = mdir / f"{name}_xgboost.joblib"
        if not fm.exists():
            print("no model", fm)
            continue
        t0 = time.time()
        d = pd.read_parquet(root / at["predictor_out"].format(grid=grid_name, epoch=e))
        X = d[P].to_numpy(np.float32)
        model = joblib.load(fm)
        bst = model.get_booster()
        bst.set_param({"device": at["xgb_device"]})
        S = bst.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]          # (n, p); last column = bias
        Sg = {g: S[:, [P.index(c) for c in cols]].sum(1) for g, cols in groups.items()}
        inv, W = block_boot_idx(d[blk].to_numpy(), at["bootstrap_reps"], rng)
        nb = W.shape[1]
        absS = np.c_[np.abs(S), np.column_stack([np.abs(Sg[g]) for g in groups])]
        names = P + [f"group:{g}" for g in groups]
        bs = np.vstack([np.bincount(inv, weights=absS[:, j], minlength=nb) for j in range(absS.shape[1])])  # (feat, blocks)
        bn = np.bincount(inv, minlength=nb)
        boot_mean = (W @ bs.T) / (W @ bn)[:, None]                        # (reps, feat)
        point = absS.mean(0)
        ip, ig = slice(0, len(P)), slice(len(P), None)
        share_pt = np.r_[point[ip] / point[ip].sum(), point[ig] / point[ig].sum()]
        share_bt = np.c_[boot_mean[:, ip] / boot_mean[:, ip].sum(1, keepdims=True),
                         boot_mean[:, ig] / boot_mean[:, ig].sum(1, keepdims=True)]
        share_boot[name] = (names, share_pt, share_bt)
        order = np.argsort(-point[ip])
        for j, nm in enumerate(names):
            imp.append(dict(dataset=name, model="xgboost", n_cells=len(d), feature=nm, mean_abs_shap=point[j],
                            share=share_pt[j], share_ci_low=np.percentile(share_bt[:, j], 2.5),
                            share_ci_high=np.percentile(share_bt[:, j], 97.5),
                            rank=(int(np.nonzero(order == j)[0][0]) + 1) if j < len(P) else np.nan))
        print(f"{name}: SHAP for {len(d):,} cells, {time.time() - t0:.0f} s; top "
              + ", ".join(f"{P[i]} {share_pt[i]:.2f}" for i in order[:4]), flush=True)

        # interactions (sample)
        k = rng.choice(len(d), size=min(at["shap_interaction_n"], len(d)), replace=False)
        I = bst.predict(xgb.DMatrix(X[k]), pred_interactions=True)[:, :-1, :-1]
        mi = np.abs(I).mean(0)
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                inter.append(dict(dataset=name, a=P[i], b=P[j], mean_abs_interaction=2 * mi[i, j], n_cells=len(k)))
        inter.extend(dict(dataset=name, a=P[i], b=P[i], mean_abs_interaction=mi[i, i], n_cells=len(k)) for i in range(len(P)))

        # dependence curves and thresholds
        for j, c in enumerate(P):
            v = d[c].to_numpy(float)
            b, nbin = binned_curve(v, S[:, j], at["threshold_bins"], at["threshold_min_bin_cells"])
            ok = b >= 0
            sv = np.bincount(b[ok], weights=v[ok], minlength=nbin)
            ss = np.bincount(b[ok], weights=S[ok, j], minlength=nbin)
            sn = np.bincount(b[ok], minlength=nbin).astype(float)
            xv, mv, nv = curve_from_sums(sv, ss, sn, at["threshold_min_bin_cells"])
            dep.extend(dict(dataset=name, feature=c, value=x_, mean_shap=m_, n=int(n_)) for x_, m_, n_ in zip(xv, mv, nv))
            if c not in at["threshold_predictors"] or len(xv) < 6:
                continue
            discrete = len(np.unique(np.round(v[v != 0], 6))) <= at["threshold_bins"]
            K = 1 if discrete else at["threshold_smooth_bins"]   # discrete bins hold many cells each: no smoothing
            Hd = at["threshold_hold_bins"]
            cr_raw = crossings(xv, mv)
            cr = crossings(xv, mv, nv, K, Hd)
            bp = breakpoint(xv, mv, nv)
            # block bootstrap: per block x bin sums
            key = inv[ok] * nbin + b[ok]
            BV = np.bincount(key, weights=v[ok], minlength=nb * nbin).reshape(nb, nbin)
            BS = np.bincount(key, weights=S[ok, j], minlength=nb * nbin).reshape(nb, nbin)
            BN = np.bincount(key, minlength=nb * nbin).reshape(nb, nbin).astype(float)
            cr_b, bp_b = [], []
            for w in W:
                xb, mb, nb_ = curve_from_sums(w @ BV, w @ BS, w @ BN, at["threshold_min_bin_cells"])
                if len(xb) < 6:
                    continue
                cb = crossings(xb, mb, nb_, K, Hd)
                cr_b.append(cb[0] if cb else np.nan)
                bp_b.append(breakpoint(xb, mb, nb_))
            cr_b, bp_b = np.array(cr_b), np.array(bp_b)
            first = cr[0] if cr else np.nan
            thr.append(dict(dataset=name, feature=c, distinct_values=int(len(np.unique(np.round(v, 6)))),
                            raw_crossings=json.dumps([round(float(z), 4) for z in cr_raw]),
                            zero_crossings=json.dumps([round(float(z), 4) for z in cr]),
                            n_crossings=len(cr), single_threshold=bool(len(cr) == 1),
                            first_crossing=first,
                            first_crossing_ci_low=np.nanpercentile(cr_b, 2.5) if np.isfinite(cr_b).any() else np.nan,
                            first_crossing_ci_high=np.nanpercentile(cr_b, 97.5) if np.isfinite(cr_b).any() else np.nan,
                            boot_share_with_crossing=float(np.isfinite(cr_b).mean()),
                            crossing_robust=bool(len(cr) > 0 and np.isfinite(cr_b).mean() >= at["threshold_min_boot_share"]),
                            breakpoint=bp, breakpoint_ci_low=np.nanpercentile(bp_b, 2.5),
                            breakpoint_ci_high=np.nanpercentile(bp_b, 97.5),
                            shap_below_first=float(mv[xv < first].mean()) if np.isfinite(first) and (xv < first).any() else np.nan,
                            shap_above_first=float(mv[xv > first].mean()) if np.isfinite(first) and (xv > first).any() else np.nan,
                            cells_above_first=int((v > first).sum()) if np.isfinite(first) else np.nan,
                            cells_nonzero=int((v != 0).sum()), n_cells=len(v)))

        # SHAP map
        if grid_name == "landsat90":
            res, x0, y0 = at["grid_landsat_m"], tr30.c, tr30.f
        else:
            with rasterio.open(root / CFG["modis"]["dir"] / f"modis_day_{e}.tif") as r:
                res, x0, y0 = r.transform.a, r.transform.c, r.transform.f
        col = np.floor((d.x.to_numpy() - x0) / res).astype(int)
        row = np.floor((y0 - d.y.to_numpy()) / res).astype(int)
        H, Wd = row.max() + 1, col.max() + 1
        bands = [(c, S[:, j]) for j, c in enumerate(P)] + [(f"group_{g}", Sg[g]) for g in groups]
        prof = dict(driver="GTiff", height=H, width=Wd, count=len(bands), dtype="float32", crs=crs, nodata=np.nan,
                    transform=from_origin(x0, y0, res, res), compress="lzw", predictor=3, tiled=True,
                    blockxsize=256, blockysize=256)
        with rasterio.open(maps / f"shap_{name}.tif", "w", **prof) as w:
            for bi, (nm, val) in enumerate(bands, 1):
                arr = np.full((H, Wd), np.nan, np.float32)
                arr[row, col] = val
                w.write(arr, bi)
                w.set_band_description(bi, nm)
        if grid_name == "landsat90":
            cell_sets[e] = (set(zip(d.x.round(1), d.y.round(1))), d[["x", "y"]].round(1), np.abs(S))

        # Random Forest ranking check
        if not a.skip_rf and (mdir / f"{name}_random_forest.joblib").exists():
            rf = joblib.load(mdir / f"{name}_random_forest.joblib")
            rows = np.load(mdir / f"{name}_rows_random_forest.npy")
            kk = rng.choice(rows, size=min(at["shap_rf_n"], len(rows)), replace=False)
            Srf = shap.TreeExplainer(rf).shap_values(X[kk], check_additivity=False)
            prf = np.abs(Srf).mean(0)
            rho = stats.spearmanr(prf, point[ip]).statistic
            for j, c in enumerate(P):
                imp.append(dict(dataset=name, model="random_forest", n_cells=len(kk), feature=c, mean_abs_shap=prf[j],
                                share=prf[j] / prf.sum(), rank=int(np.nonzero(np.argsort(-prf) == j)[0][0]) + 1,
                                rf_xgb_rank_spearman=rho))
            print(f"  RF TreeSHAP on {len(kk):,} cells: ranking Spearman with XGBoost {rho:.2f}")
        print(f"  done {time.time() - t0:.0f} s", flush=True)

    # 5.5 change: epochs (landsat90) and day vs night (MODIS)
    ch = []

    def diff(nA, nB, kind):
        if nA not in share_boot or nB not in share_boot:
            return
        names, pa, ba = share_boot[nA]
        _, pb, bb = share_boot[nB]
        for j, nm in enumerate(names):
            dl = bb[:, j] - ba[:, j]     # independent bootstraps of the two datasets
            ch.append(dict(comparison=kind, from_=nA, to=nB, feature=nm, share_from=pa[j], share_to=pb[j],
                           change=pb[j] - pa[j], ci_low=np.percentile(dl, 2.5), ci_high=np.percentile(dl, 97.5),
                           ci_excludes_zero=bool(np.percentile(dl, 2.5) > 0 or np.percentile(dl, 97.5) < 0)))

    ep = CFG["lulc"]["epochs"]
    for i in range(len(ep) - 1):
        diff(f"landsat90_{ep[i]}", f"landsat90_{ep[i + 1]}", "epoch_to_epoch")
    diff(f"landsat90_{ep[0]}", f"landsat90_{ep[-1]}", "first_to_last_epoch")
    for e in at["modis_epochs"]:
        diff(f"modis1km_{e}_day", f"modis1km_{e}_night", "day_to_night")
    for part in ("day", "night"):
        diff(f"modis1km_{at['modis_epochs'][0]}_{part}", f"modis1km_{at['modis_epochs'][-1]}_{part}", f"modis_{part}_epochs")
    if len(cell_sets) == len(ep):          # common-cell sensitivity
        common = set.intersection(*[c[0] for c in cell_sets.values()])
        for e, (_, xy, A) in cell_sets.items():
            m = np.array([t in common for t in zip(xy.x, xy.y)])
            s = A[m].mean(0)
            for j, c in enumerate(P):
                ch.append(dict(comparison="common_cells_share", from_=f"landsat90_{e}", to="", feature=c,
                               share_from=s[j] / s.sum(), n_common=int(m.sum())))

    def save(df, fname, keys=("dataset",)):
        fo = tab / fname
        if fo.exists() and a.datasets and keys[0] in df:
            old = pd.read_csv(fo)
            df = pd.concat([old[~old[keys[0]].isin(df[keys[0]].unique())], df], ignore_index=True)
        df.to_csv(fo, index=False)

    save(pd.DataFrame(imp), "T5_shap_importance.csv")
    save(pd.DataFrame(inter), "T5_shap_interactions.csv")
    save(pd.DataFrame(thr), "T5_shap_thresholds.csv")
    save(pd.DataFrame(dep), "T5_shap_dependence.csv")
    if ch:
        pd.DataFrame(ch).rename(columns={"from_": "from"}).to_csv(tab / "T_shap_change.csv", index=False)
    print("written")


if __name__ == "__main__":
    main()
