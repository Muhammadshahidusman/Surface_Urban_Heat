"""
07b_suhi_reference_sensitivity.py | Riyadh SUHI | Phase 4, task 4.3 sensitivity (D-43)

Is SUHI intensity robust to how well the rural reference (D-31) matches the city? Built-up land and the
reference differ in elevation and in the Landsat paths that see them (a summer median mixes the dates of
path 165 and path 166 only where both exist). The D-31 zone stays the main reference; this script
re-weights it, it does not redraw it.

SUHI(variant) = sum_k w_k (mean LST built-up in stratum k - mean LST reference in stratum k),
  w_k = share of the built-up land in stratum k. Strata with too few reference pixels are dropped and
  matched_share gives the built-up share that keeps a reference.
Variants
  raw             one stratum: must reproduce T_suhi_series.csv (checked)
  elev_<B>m       elevation bins of B metres (suhi.reference_sensitivity.elevation_bin_m, *_sensitivity_m)
  path            Landsat path coverage (166 only, both, 165 only)         Landsat only
  path_elev_<B>m  path coverage x elevation bin                            Landsat only
  overlap         built-up and reference both seen by paths 165 and 166    Landsat only
  overlap_elev_<B>m  the same, in elevation bins                           Landsat only
Built-up maps: suhi.reference_sensitivity.builtup_maps (latest = epoch rule of D-33, or one fixed epoch).

Path coverage: each 30 m pixel gets the footprint combination of the three WRS-2 tiles whose scene counts
(trend.scene_table) fit its n_valid best over the summers footprint_years (least absolute error).
Elevation: Copernicus DEM GLO-30 (attribution.dem_dir), bilinear to the 30 m grid as in 13_predictors.py;
mean per 1 km cell for MODIS.

Outputs: suhi.reference_sensitivity.{series_table, trend_table, comparability_table, path_coverage_map}
Run:  python src/python/07b_suhi_reference_sensitivity.py [--root DIR]   (after 07_suhi_series.py)
Needs numpy, pandas, scipy, rasterio, pymannkendall, pyyaml.
"""
import argparse
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE.parent / "config.yaml", encoding="utf-8"))
FINE = 25                                  # m, finest elevation bin; every bin width is a multiple of it
TILES = [(165, 43), (166, 42), (166, 43)]  # WRS-2 path, row over the study area


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S7, S8 = load("07_suhi_series"), load("08_trends")


def dem_on_grid(root, shape, tr, crs):
    srcs = [rasterio.open(t) for t in sorted((root / CFG["attribution"]["dem_dir"]).glob("*.tif"))]
    mos, mtr = merge(srcs)
    dem = np.full(shape, np.nan, np.float32)
    reproject(mos[0], dem, src_transform=mtr, src_crs=srcs[0].crs, dst_transform=tr, dst_crs=crs,
              resampling=Resampling.bilinear, src_nodata=srcs[0].nodata, dst_nodata=np.nan)
    for s in srcs:
        s.close()
    return dem


def path_coverage(root, rs, inside):
    """1 = path 166 only, 2 = both paths, 3 = path 165 only, 0 = outside."""
    sc = pd.read_csv(root / CFG["trend"]["scene_table"], usecols=["year", "path", "row"])
    n = sc.groupby(["year", "path", "row"]).size()
    combos = [c for c in product((0, 1), repeat=3) if any(c)]
    err = np.zeros((len(combos), int(inside.sum())), np.int32)
    for y in range(rs["footprint_years"][0], rs["footprint_years"][1] + 1):
        with rasterio.open(root / CFG["lst"]["landsat_dir"] / f"lst_summer_{y}.tif") as r:
            nv = np.nan_to_num(r.read(4)[inside]).astype(np.int32)
        cnt = [int(n.get((y, p, w), 0)) for p, w in TILES]
        for i, c in enumerate(combos):
            err[i] += np.abs(nv - sum(a * b for a, b in zip(c, cnt)))
    cls = np.array([2 if c[0] and (c[1] or c[2]) else (3 if c[0] else 1) for c in combos], np.uint8)
    best = err.argmin(0)
    out = np.zeros(inside.shape, np.uint8)
    out[inside] = cls[best]
    print(f"path coverage: median absolute misfit {np.median(err.min(0)):.0f} views over "
          f"{rs['footprint_years'][1] - rs['footprint_years'][0] + 1} summers")
    return out


def stratified(sb, nb, sr, nr, min_ref):
    """Arrays over strata: LST sums and counts of built-up and reference. Returns SUHI and matched share."""
    ok = (nr >= min_ref) & (nb > 0)
    if not ok.any():
        return np.nan, 0.0
    d = sb[ok] / nb[ok] - sr[ok] / nr[ok]
    return float((nb[ok] * d).sum() / nb[ok].sum()), float(nb[ok].sum() / nb.sum())


def main():
    su, lc, ls, mo = CFG["suhi"], CFG["lulc"], CFG["lst"], CFG["modis"]
    rs = su["reference_sensitivity"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=CFG["paths"]["root"])
    root = Path(ap.parse_args().root)
    tab = root / CFG["paths"]["tables"]
    widths = [rs["elevation_bin_m"]] + list(rs["elevation_bin_sensitivity_m"])
    assert all(w % FINE == 0 for w in widths)
    W = rs["elevation_bin_m"]
    bu_code = {v: int(k) for k, v in lc["classes"].items()}["built_up"]

    with rasterio.open(root / su["reference_zone_map"]) as r:
        ref, tr, crs, prof = r.read(1) == 1, r.transform, r.crs, r.profile
    built = {}
    for e in lc["epochs"]:
        with rasterio.open(root / lc["analysis_map"].format(tag=f"{S7.EPOCH_ID[e]}_{e}")) as r:
            assert r.transform == tr
            m = r.read(1)
        built[e] = m == bu_code
        inside = m > 0
    dem = dem_on_grid(root, ref.shape, tr, crs)
    cov = path_coverage(root, rs, inside)
    prof.update(dtype="uint8", compress="lzw", nodata=0)
    with rasterio.open(root / rs["path_coverage_map"], "w", **prof) as w:
        w.write(cov, 1)

    # how comparable are built-up land and the reference?
    px = CFG["landsat"]["scale_m"] ** 2 / 1e6
    comp = []
    for nm, m in [(f"builtup_{e}", built[e]) for e in lc["epochs"]] + [("reference", ref)]:
        z = dem[m]
        comp.append(dict(zone=nm, km2=m.sum() * px, elev_mean_m=np.nanmean(z), elev_p10_m=np.nanpercentile(z, 10),
                         elev_p90_m=np.nanpercentile(z, 90),
                         **{f"pct_{k}": 100 * float((cov[m] == c).mean())
                            for c, k in ((1, "path166_only"), (2, "both_paths"), (3, "path165_only"))}))
    comp = pd.DataFrame(comp)
    comp.to_csv(root / rs["comparability_table"], index=False)
    print(comp.round(1).to_string(index=False))

    e0 = int(np.nanmin(dem[inside]) // FINE)
    ne = int(np.nanmax(dem[inside]) // FINE) - e0 + 1
    key = np.where(inside & np.isfinite(dem), cov.astype(np.int32) * ne + (np.nan_to_num(dem) // FINE).astype(np.int32) - e0, -1)
    key = key.astype(np.int32)

    def coarse(a, width):
        """(4 coverage classes, fine bins) -> the same with bins of `width` aligned to multiples of it."""
        g = (np.arange(ne) + e0) // (width // FINE)
        g -= g.min()
        o = np.zeros((4, g.max() + 1))
        for c in range(4):
            o[c] = np.bincount(g, weights=a[c], minlength=g.max() + 1)
        return o

    rows = []

    def put(y, sensor, bm, variant, v, share):
        rows.append(dict(year=y, sensor=sensor, builtup_map=bm, variant=variant, suhi_C=v, matched_share=share))

    maps = rs["builtup_maps"]
    for y in range(ls["years"][0], ls["years"][1] + 1):
        with rasterio.open(root / ls["landsat_dir"] / f"lst_summer_{y}.tif") as r:
            assert r.transform == tr
            lst, nv = r.read(1), r.read(4)
        good = np.isfinite(lst) & (nv >= ls["min_valid_obs_per_pixel"]) & (key >= 0)

        def agg(m):
            k = key[m & good]
            return [np.bincount(k, weights=w, minlength=4 * ne).reshape(4, ne).astype(float)
                    for w in (lst[m & good].astype(np.float64), None)]
        sr, nr = agg(ref)
        cache = {}
        for bm in maps:
            e = S7.epoch_for(y, lc["epochs"]) if bm == "latest" else int(bm)
            if e not in cache:
                cache[e] = agg(built[e])
            sb, nb = cache[e]
            A = (sb, nb, sr, nr)
            q = rs["min_ref_px_per_stratum"]
            put(y, "landsat_day", bm, "raw", *stratified(*[np.array([a.sum()]) for a in A], 1))
            for w in widths:
                put(y, "landsat_day", bm, f"elev_{w}m", *stratified(*[coarse(a, w).sum(0) for a in A], q))
            put(y, "landsat_day", bm, "path", *stratified(*[a.sum(1) for a in A], q))
            put(y, "landsat_day", bm, f"path_elev_{W}m", *stratified(*[coarse(a, W).ravel() for a in A], q))
            # overlap: matched_share is relative to built-up land inside the overlap
            put(y, "landsat_day", bm, "overlap", *stratified(*[np.array([a[2].sum()]) for a in A], q))
            put(y, "landsat_day", bm, f"overlap_elev_{W}m", *stratified(*[coarse(a, W)[2] for a in A], q))
        print(y, "Landsat", flush=True)

    # MODIS, 1 km cells
    geo = None
    for y in range(mo["years"][0], mo["years"][1] + 1):
        for part in ("day", "night"):
            v, tr1, sh = S7.read1(root / mo["dir"] / f"modis_{part}_{y}.tif")
            if geo is None or geo[0] != (tr1, sh):
                ok30 = inside & np.isfinite(dem)
                ro, co = np.nonzero(ok30)
                mc = np.floor((tr.c + (co + 0.5) * tr.a - tr1.c) / tr1.a).astype(int)
                mr = np.floor((tr.f + (ro + 0.5) * tr.e - tr1.f) / tr1.e).astype(int)
                t = (mc >= 0) & (mc < sh[1]) & (mr >= 0) & (mr < sh[0])
                i = mr[t] * sh[1] + mc[t]
                n = np.bincount(i, minlength=sh[0] * sh[1])
                el = (np.bincount(i, weights=dem[ok30][t], minlength=sh[0] * sh[1]) / np.maximum(n, 1)).reshape(sh)
                geo = ((tr1, sh), el, {e: S7.share_to_cells(built[e], tr, tr1, sh) for e in lc["epochs"]},
                       S7.share_to_cells(ref, tr, tr1, sh))
            _, el, sbu, sre = geo
            good = np.isfinite(v) & (v != 0)
            R = good & (sre >= su["modis_ref_min_share"])
            for bm in maps:
                e = S7.epoch_for(y, lc["epochs"]) if bm == "latest" else int(bm)
                U = good & (sbu[e] >= su["modis_urban_min_share"])
                put(y, f"modis_{part}", bm, "raw", v[U].mean() - v[R].mean(), 1.0)
                for w in widths:
                    b = (el // w).astype(int)
                    L = b.max() + 1
                    a = [np.bincount(b[M], weights=z, minlength=L).astype(float)
                         for M in (U, R) for z in (v[M], None)]
                    put(y, f"modis_{part}", bm, f"elev_{w}m", *stratified(*a, rs["min_ref_cells_per_bin"]))

    t = pd.DataFrame(rows)
    t["used_in_trend"] = t.matched_share >= rs["min_matched_share"]
    t.to_csv(root / rs["series_table"], index=False)

    # regression check: raw + latest map = the published series
    pub = pd.read_csv(tab / "T_suhi_series.csv").set_index("year")
    for s, c in (("landsat_day", "landsat_suhi_C_all"), ("modis_day", "modis_day_suhi_C"), ("modis_night", "modis_night_suhi_C")):
        x = t[(t.sensor == s) & (t.builtup_map == "latest") & (t.variant == "raw")].set_index("year").suhi_C
        dmax = (x - pub[c]).abs().max()
        print(f"check raw against T_suhi_series.csv, {s}: max difference {dmax:.2e} C")
        assert dmax < 1e-3, f"{s}: raw variant does not reproduce T_suhi_series.csv"

    tc = CFG["trend"]
    out = []
    for (s, bm, va), g in t[t.used_in_trend].groupby(["sensor", "builtup_map", "variant"], sort=False):
        x = g.set_index("year").suhi_C
        sub = {"base": x}
        if s == "landsat_day":
            sub["excl_2003_2010"] = x[~x.index.isin(tc["sensitivity_exclude_years"])]
        else:
            sub["to_2021"] = x[x.index <= tc["modis_drift_end_year"]]
        for per, z in sub.items():
            rw = S8.trend_row(s, va, z.index, z.values, tc["alpha"], tc["slope_unit_years"])
            out.append({"series": s, "builtup_map": bm, "reference": va, "period": per,
                        **{k: w for k, w in rw.items() if k not in ("series", "variant")}})
    out = pd.DataFrame(out)
    out.to_csv(root / rs["trend_table"], index=False)
    print("wrote", rs["series_table"], rs["trend_table"], rs["comparability_table"], rs["path_coverage_map"])


if __name__ == "__main__":
    main()
