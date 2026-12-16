"""
02_accuracy_area.py | Riyadh SUHI | Phase 2, task 2.5 (D-26, D-28, D-29)

Accuracy assessment and error-adjusted areas (Olofsson et al., 2014) for the LULC epochs that have
an independent reference sample, plus mapped areas for every epoch.

Inputs (all paths from src/config.yaml, lulc.reference_sample):
  data/raw/reference/04_ref_<TAG>_labelled.csv   locked blind labels (ref_class 1-4, confidence 1-3)
  data/raw/reference/key/04_ref_<TAG>_key.csv     map class per point_id (from 04_reference_sample.js)
  data/raw/reference/04_strata_<TAG>.csv          mapped pixels per class (unweighted, map grid)

Outputs (outputs/tables/):
  T2_accuracy_overall.csv     overall accuracy, 95% CI, SE, and the confidence-2/3 sensitivity
  T2_accuracy_class.csv       user's and producer's accuracy with 95% CI
  T2_confusion_<TAG>.csv      sample counts, rows = map class, columns = reference class
  T3_areas.csv                mapped area (all epochs); error-adjusted area with 95% CI (validated epochs)
  T3_builtup_change.csv       built-up change between epochs from MAPPED areas (D-29 reporting rule)

Estimators: Olofsson et al. (2014), equations 2-7 (stratified random sampling, strata = map classes).
Run:  python src/python/02_accuracy_area.py            (uses paths.root from config)
      python src/python/02_accuracy_area.py --root DIR (another copy of the project)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))

EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}


def tag(year):
    return f"{EPOCH_ID[year]}_{year}"


def olofsson(n, npx, z):
    """n: DataFrame of sample counts (map rows x reference columns); npx: mapped pixels per class."""
    k = list(n.index)
    ni = n.sum(axis=1)
    w = npx / npx.sum()
    p = n.div(ni, axis=0).mul(w, axis=0)                       # estimated area proportions p_ij
    oa = float(np.trace(p.values))
    u = pd.Series(np.diag(n) / ni.values, index=k)
    se_u = np.sqrt(u * (1 - u) / (ni - 1))
    se_oa = float(np.sqrt((w ** 2 * u * (1 - u) / (ni - 1)).sum()))
    pj = p.sum(axis=0)
    pa = pd.Series(np.diag(p) / pj.values, index=k)
    nj_hat = n.div(ni, axis=0).mul(npx, axis=0).sum(axis=0)    # estimated pixels per reference class
    se_pa = {}
    for j in k:
        t1 = npx[j] ** 2 * (1 - pa[j]) ** 2 * u[j] * (1 - u[j]) / (ni[j] - 1)
        t2 = sum(npx[i] ** 2 * (n.loc[i, j] / ni[i]) * (1 - n.loc[i, j] / ni[i]) / (ni[i] - 1)
                 for i in k if i != j)
        se_pa[j] = np.sqrt(t1 + pa[j] ** 2 * t2) / nj_hat[j]
    se_p = pd.Series({j: np.sqrt((w ** 2 * (n[j] / ni) * (1 - n[j] / ni) / (ni - 1)).sum()) for j in k})
    return dict(oa=oa, se_oa=se_oa, ua=u, se_ua=se_u, pa=pa, se_pa=pd.Series(se_pa), pj=pj, se_pj=se_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)

    rs = CFG["lulc"]["reference_sample"]
    z = {0.95: 1.959964}[rs["confidence"]]
    classes = [int(c) for c in CFG["lulc"]["classes"]]
    names = {int(c): v for c, v in CFG["lulc"]["classes"].items()}
    px_km2 = CFG["landsat"]["scale_m"] ** 2 / 1e6
    ref_dir = root / rs["reference_dir"]
    out = root / CFG["paths"]["tables"]
    out.mkdir(parents=True, exist_ok=True)

    overall, per_class, areas = [], [], []
    for year in CFG["lulc"]["epochs"]:
        t = tag(year)
        st = pd.read_csv(ref_dir / f"04_strata_{t}.csv")
        npx = st.set_index("class")["mapped_px"].reindex(classes).astype(float)
        a_tot = npx.sum() * px_km2
        validated = year in rs["validated_epochs"]
        row = {c: dict(year=year, epoch=t, class_code=c, class_name=names[c],
                       mapped_km2=npx[c] * px_km2, validated=validated) for c in classes}
        if validated:
            lab = pd.read_csv(ref_dir / f"04_ref_{t}_labelled.csv")
            key = pd.read_csv(ref_dir / "key" / f"04_ref_{t}_key.csv")
            df = lab.merge(key[["point_id", "map_class"]], on="point_id", validate="1:1")
            assert len(df) == sum(rs["allocation"].values()), f"{t}: {len(df)} labelled points"
            assert df.ref_class.isin(classes).all() and df.confidence.isin([1, 2, 3]).all(), t
            n = pd.crosstab(df.map_class, df.ref_class).reindex(index=classes, columns=classes,
                                                                fill_value=0).astype(int)
            n.index.name, n.columns.name = "map_class", "ref_class"
            n.to_csv(out / f"T2_confusion_{t}.csv")
            r = olofsson(n.astype(float), npx, z)
            hi = df[df.confidence >= 2]
            n2 = pd.crosstab(hi.map_class, hi.ref_class).reindex(index=classes, columns=classes,
                                                                 fill_value=0).astype(float)
            r2 = olofsson(n2, npx, z)
            overall.append(dict(year=year, epoch=t, n_points=len(df), overall_acc=r["oa"],
                                ci95=z * r["se_oa"], se=r["se_oa"],
                                gate_pass=bool(r["oa"] >= rs["gate"]["overall_min"]
                                               and r["ua"][1] >= rs["gate"]["builtup_ua_min"]),
                                n_conf23=len(hi), overall_acc_conf23=r2["oa"]))
            for c in classes:
                per_class.append(dict(year=year, epoch=t, class_name=names[c], n_sample=int(n.loc[c].sum()),
                                      users_acc=r["ua"][c], users_ci95=z * r["se_ua"][c],
                                      producers_acc=r["pa"][c], producers_ci95=z * r["se_pa"][c]))
                row[c].update(adjusted_km2=r["pj"][c] * a_tot, adjusted_ci95_km2=z * r["se_pj"][c] * a_tot)
        areas += list(row.values())

    pd.DataFrame(overall).to_csv(out / "T2_accuracy_overall.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "T2_accuracy_class.csv", index=False)
    ar = pd.DataFrame(areas)
    ar.to_csv(out / "T3_areas.csv", index=False)

    bu = ar[ar.class_code == 1].set_index("year")["mapped_km2"]
    yrs = CFG["lulc"]["epochs"]
    pairs = list(zip(yrs[:-1], yrs[1:])) + [(yrs[0], yrs[-1])]
    ch = pd.DataFrame([dict(period=f"{a}-{b}", builtup_mapped_start_km2=bu[a], builtup_mapped_end_km2=bu[b],
                            change_km2=bu[b] - bu[a], change_pct=100 * (bu[b] / bu[a] - 1),
                            annual_rate_pct=100 * ((bu[b] / bu[a]) ** (1 / (b - a)) - 1)) for a, b in pairs])
    ch.to_csv(out / "T3_builtup_change.csv", index=False)

    pd.set_option("display.width", 160)
    print(pd.DataFrame(overall).round(4).to_string(index=False))
    print(pd.DataFrame(per_class).round(3).to_string(index=False))
    print(ar.round(1).to_string(index=False))
    print(ch.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
