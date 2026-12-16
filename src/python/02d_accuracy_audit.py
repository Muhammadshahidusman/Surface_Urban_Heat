"""
02d_accuracy_audit.py | Riyadh SUHI | Writing phase (manuscript correction instructions v2, Issue 1)

Independent audit of the accuracy assessment of 02_accuracy_area.py for the validated epochs (2013, 2025).
Nothing in the pipeline is changed; the script recomputes from the raw inputs and compares.

Checks
  1. Map version: the stratum pixel counts (04_strata_<TAG>.csv, the sampling weights W_i) equal the pixel counts of
     the classified map data/processed/lulc_<TAG>.tif inside the study area (the map the sample was drawn from), and
     the map class stored in the sample key equals that map's value at every reference point.
  2. Temporal consistency: no reference point falls on a pixel that 02b_temporal_consistency.py reassigned
     (value in lulc_<TAG>.tif differs from lulc_<TAG>_tc.tif).
  3. Estimates: area-weighted error matrix p_ij = W_i n_ij / n_i+ (rows = map classes, columns = reference
     classes); OA = sum p_ii; UA_i = p_ii / W_i; PA_j = p_jj / sum_i p_ij; variances of OA, UA and PA from the
     stratified estimators in Olofsson et al. (2014), written here from the equations, not copied.
     Compared with outputs/tables/T2_accuracy_overall.csv and T2_accuracy_class.csv.
  4. Confidence intervals: stratified bootstrap (resampling within each map-class stratum, 5,000 replicates,
     seed 42) as a check of the analytical variance; percentile 95% intervals.
  5. For contrast only: the unweighted column proportions n_jj / n_+j (not valid for this stratified design).

Outputs: outputs/qc/T_accuracy_audit.csv (one row per epoch, class and statistic) and
         outputs/manuscript/ACCURACY_AUDIT.md (report).
Run:  python src/python/02d_accuracy_audit.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio import features

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "src/config.yaml", encoding="utf-8"))
EPOCH_ID = {1989: "E1", 2001: "E2", 2013: "E3", 2025: "E4"}
Z = 1.959964


def estimates(n, w):
    """n: counts (map rows x reference columns, numpy), w: stratum weights. Returns point estimates and SEs."""
    ni = n.sum(1)
    q = n / ni[:, None]                      # within-stratum proportions
    p = w[:, None] * q                       # area-weighted error matrix
    k = len(w)
    oa = np.trace(p)
    ua = np.diag(q)
    pj = p.sum(0)
    pa = np.diag(p) / pj
    var_oa = np.sum(w ** 2 * ua * (1 - ua) / (ni - 1))
    var_ua = ua * (1 - ua) / (ni - 1)
    # PA variance with N_i = mapped pixels; N cancels, so the weights are used directly
    var_pa = np.empty(k)
    for j in range(k):
        t1 = w[j] ** 2 * (1 - pa[j]) ** 2 * ua[j] * (1 - ua[j]) / (ni[j] - 1)
        t2 = sum(w[i] ** 2 * q[i, j] * (1 - q[i, j]) / (ni[i] - 1) for i in range(k) if i != j)
        var_pa[j] = (t1 + pa[j] ** 2 * t2) / pj[j] ** 2
    var_pj = np.array([np.sum(w ** 2 * q[:, j] * (1 - q[:, j]) / (ni - 1)) for j in range(k)])
    return dict(p=p, oa=oa, se_oa=np.sqrt(var_oa), ua=ua, se_ua=np.sqrt(var_ua), pa=pa, se_pa=np.sqrt(var_pa),
                pj=pj, se_pj=np.sqrt(var_pj))


def bootstrap(df, classes, w, reps, rng):
    oa, ua, pa = [], [], []
    groups = [df[df.map_class == c].ref_class.to_numpy() for c in classes]
    for _ in range(reps):
        n = np.zeros((len(classes), len(classes)))
        for i, g in enumerate(groups):
            s = rng.choice(g, size=len(g), replace=True)
            n[i] = [(s == c).sum() for c in classes]
        e = estimates(n, w)
        oa.append(e["oa"]); ua.append(e["ua"]); pa.append(e["pa"])
    f = lambda a: np.nanpercentile(np.array(a), [2.5, 97.5], axis=0)
    return f(oa), f(ua), f(pa)


def sample(path, xs, ys):
    with rasterio.open(path) as r:
        return np.array([v[0] for v in r.sample(zip(xs, ys))])


def main():
    rs = CFG["lulc"]["reference_sample"]
    classes = [int(c) for c in CFG["lulc"]["classes"]]
    names = {1: "built_up", 2: "vegetation", 3: "barren", 4: "water"}
    ref_dir = ROOT / rs["reference_dir"]
    px_km2 = CFG["landsat"]["scale_m"] ** 2 / 1e6
    aoi = gpd.read_file(ROOT / CFG["paths"]["boundary_shp"]).to_crs(CFG["crs"]["working"])
    t_over = pd.read_csv(ROOT / "outputs/tables/T2_accuracy_overall.csv").set_index("year")
    t_cls = pd.read_csv(ROOT / "outputs/tables/T2_accuracy_class.csv").set_index(["year", "class_name"])
    t_area = pd.read_csv(ROOT / "outputs/tables/T3_areas.csv").set_index(["year", "class_code"])
    rng = np.random.default_rng(42)
    rows, md = [], []
    md.append("# Accuracy audit, 2013 and 2025 (Issue 1)\n")
    md.append("Written by `src/python/02d_accuracy_audit.py` from the raw reference files. Rows = mapped classes, "
              "columns = reference classes. Estimators: stratified estimators of Olofsson et al. (2014) with the "
              "mapped-class area shares as weights. Bootstrap: 5,000 stratified replicates, seed 42.\n")
    for year in rs["validated_epochs"]:
        tg = f"{EPOCH_ID[year]}_{year}"
        st = pd.read_csv(ref_dir / f"04_strata_{tg}.csv").set_index("class")
        npx = st["mapped_px"].reindex(classes).to_numpy(float)
        w = npx / npx.sum()
        lab = pd.read_csv(ref_dir / f"04_ref_{tg}_labelled.csv")
        key = pd.read_csv(ref_dir / "key" / f"04_ref_{tg}_key.csv")
        df = lab.merge(key[["point_id", "map_class"]], on="point_id", validate="1:1")

        # 1. map version
        mp = ROOT / f"data/processed/lulc_{tg}.tif"
        tcp = ROOT / CFG["lulc"]["analysis_map"].format(tag=tg)
        with rasterio.open(mp) as r:
            a = r.read(1)
            inside = features.rasterize([(g, 1) for g in aoi.geometry], out_shape=a.shape, transform=r.transform,
                                        fill=0).astype(bool)
        cnt = np.array([np.sum((a == c) & inside) for c in classes], float)
        cnt_all = np.array([np.sum(a == c) for c in classes], float)
        v_map = sample(mp, df.x_utm, df.y_utm)
        v_tc = sample(tcp, df.x_utm, df.y_utm)
        key_match = int((v_map == df.map_class.to_numpy()).sum())
        reassigned = int((v_map != v_tc).sum())
        with rasterio.open(tcp) as r:
            changed_px = int(np.sum((r.read(1) != a) & inside))
        mapped_t3 = np.array([t_area.loc[(year, c), "mapped_km2"] for c in classes])

        # 3. estimates
        n = pd.crosstab(df.map_class, df.ref_class).reindex(index=classes, columns=classes, fill_value=0)
        e = estimates(n.to_numpy(float), w)
        boa, bua, bpa = bootstrap(df, classes, w, 5000, rng)
        raw_pa = np.diag(n.to_numpy()) / n.to_numpy().sum(0)

        md.append(f"\n## {year} ({tg})\n")
        md.append("### Map version and weights\n")
        md.append("| Class | Stratum pixels (04_strata) | Pixels of lulc map in study area | Pixels of whole map grid | "
                  "W_i | Mapped area (km²) | Table 3 mapped area (km²) |\n|---|---:|---:|---:|---:|---:|---:|")
        for i, c in enumerate(classes):
            md.append(f"| {names[c]} | {npx[i]:,.0f} | {cnt[i]:,.0f} | {cnt_all[i]:,.0f} | {w[i]:.6f} | "
                      f"{npx[i] * px_km2:,.4f} | {mapped_t3[i]:,.4f} |")
        md.append(f"\nSample key map class equals the value of `lulc_{tg}.tif` at {key_match} of {len(df)} points. "
                  f"Pixels reassigned by the temporal consistency rule in the study area: {changed_px:,}; reference "
                  f"points on a reassigned pixel: {reassigned}.\n")
        md.append("### Sample counts n_ij\n")
        md.append("| Map \\ Reference | " + " | ".join(names[c] for c in classes) + " | n_i+ |\n|---|" +
                  "---:|" * (len(classes) + 1))
        for i, c in enumerate(classes):
            md.append(f"| {names[c]} | " + " | ".join(str(int(v)) for v in n.iloc[i]) + f" | {int(n.iloc[i].sum())} |")
        md.append("\n### Area-weighted error matrix p_ij = W_i n_ij / n_i+\n")
        md.append("| Map \\ Reference | " + " | ".join(names[c] for c in classes) + " | W_i |\n|---|" +
                  "---:|" * (len(classes) + 1))
        for i, c in enumerate(classes):
            md.append(f"| {names[c]} | " + " | ".join(f"{v:.6f}" for v in e["p"][i]) + f" | {w[i]:.6f} |")
        md.append("| Estimated reference share p_+j | " + " | ".join(f"{v:.6f}" for v in e["pj"]) + " | 1 |")

        md.append("\n### Accuracy: recomputed against the published tables\n")
        md.append("| Statistic | Recomputed | 95% CI (analytical) | 95% CI (bootstrap) | Published (T2) | "
                  "Published CI half-width | Unweighted column proportion (not valid) |\n|---|---:|---:|---:|---:|---:|---:|")
        po = t_over.loc[year]
        md.append(f"| OA | {e['oa']:.4f} | ±{Z * e['se_oa']:.4f} | {boa[0]:.4f} to {boa[1]:.4f} | "
                  f"{po.overall_acc:.4f} | ±{po.ci95:.4f} | |")
        rows.append(dict(year=year, class_name="all", statistic="OA", recomputed=e["oa"], ci95=Z * e["se_oa"],
                         boot_lo=boa[0], boot_hi=boa[1], published=po.overall_acc, published_ci95=po.ci95))
        for i, c in enumerate(classes):
            pc = t_cls.loc[(year, names[c])]
            for s, val, se, b, pub, pci, raw in (
                    ("UA", e["ua"][i], e["se_ua"][i], bua[:, i], pc.users_acc, pc.users_ci95, None),
                    ("PA", e["pa"][i], e["se_pa"][i], bpa[:, i], pc.producers_acc, pc.producers_ci95, raw_pa[i])):
                md.append(f"| {s} {names[c]} | {val:.4f} | ±{Z * se:.4f} | {b[0]:.4f} to {b[1]:.4f} | {pub:.4f} | "
                          f"±{pci:.4f} | {'' if raw is None else f'{raw:.4f}'} |")
                rows.append(dict(year=year, class_name=names[c], statistic=s, recomputed=val, ci95=Z * se,
                                 boot_lo=b[0], boot_hi=b[1], published=pub, published_ci95=pci,
                                 unweighted_col=raw))
        md.append("")
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out.recomputed - out.published).abs()
    out["ci_diff"] = (out.ci95 - out.published_ci95).abs()
    (ROOT / "outputs/qc").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/qc/T_accuracy_audit.csv", index=False)
    md.append("## Verdict\n")
    md.append(f"Largest difference between recomputed and published estimates: {out.abs_diff.max():.2e}; "
              f"largest difference in CI half-width: {out.ci_diff.max():.2e}.\n")
    (ROOT / "outputs/manuscript/ACCURACY_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
