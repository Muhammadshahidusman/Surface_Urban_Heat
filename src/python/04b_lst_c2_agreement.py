"""
04b_lst_c2_agreement.py | Riyadh SUHI | Phase 3, task 3.3 (summary for the manuscript)

Agreement of the single-channel summer LST (LST_ged, ASTER GED emissivity, D-06, D-22) with the Landsat
Collection 2 Level-2 surface temperature product (ST_c2), summarised by sensor from the per-scene table
written by src/gee/05_lst_landsat.js (config lst.validation.scene_table).

Each scene row holds, over the AOI on a 300 m grid: n_px valid cells, the mean difference
(bias = LST_ged - ST_c2), the root mean square difference (rmse) and the scene means of LST_ged, LST_ndvi
(NDVI-threshold emissivity sensitivity run) and ST_c2. Pooled values over a group of scenes are exact:
  pooled bias = sum(n_px * bias) / sum(n_px)
  pooled RMSE = sqrt(sum(n_px * rmse^2) / sum(n_px))     (rmse^2 is the scene mean squared difference)
Gate (D-20): per-scene RMSE below lst.validation.gate_rmse_k.
The emissivity sensitivity is the pixel-weighted mean of the scene-mean difference LST_ged - LST_ndvi.

Output: lst.validation.c2_agreement_table (one row per sensor and one for all scenes); printed summary.
Run:  python src/python/04b_lst_c2_agreement.py [--root DIR]
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import yaml

SENSOR_ORDER = ["L5", "L7", "L8", "L9"]


def summarise(g, gate):
    w = g.n_px.astype(float)
    return pd.Series({
        "n_scenes": len(g),
        "years": f"{int(g.year.min())}-{int(g.year.max())}",
        "n_px_total": int(w.sum()),
        "pooled_bias_K": float((w * g.bias_ged_minus_c2).sum() / w.sum()),
        "pooled_rmse_K": float(np.sqrt((w * g.rmse_ged_vs_c2 ** 2).sum() / w.sum())),
        "median_scene_rmse_K": float(g.rmse_ged_vs_c2.median()),
        "p95_scene_rmse_K": float(g.rmse_ged_vs_c2.quantile(0.95)),
        "max_scene_rmse_K": float(g.rmse_ged_vs_c2.max()),
        "scenes_over_gate": int((g.rmse_ged_vs_c2 >= gate).sum()),
        "pct_scenes_over_gate": float(100 * (g.rmse_ged_vs_c2 >= gate).mean()),
        "mean_ged_minus_ndvi_K": float((w * (g.lst_ged_mean - g.lst_ndvi_mean)).sum() / w.sum()),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2])
    root = pathlib.Path(ap.parse_args().root)
    cfg = yaml.safe_load(open(root / "src/config.yaml", encoding="utf-8"))
    v = cfg["lst"]["validation"]
    gate = float(v["gate_rmse_k"])
    d = pd.read_csv(root / v["scene_table"])
    d = d[(d.rmse_ged_vs_c2 != -9999) & (d.n_px > 0)]          # -9999: scene without a valid comparison
    y0, y1 = cfg["lst"]["years"]
    d = d[d.year.between(y0, y1)]

    rows = [summarise(d[d.sensor == s], gate).rename(s) for s in SENSOR_ORDER if (d.sensor == s).any()]
    rows.append(summarise(d, gate).rename("all"))
    out = pd.DataFrame(rows)
    out.index.name = "sensor"
    path = root / v["c2_agreement_table"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(path)

    print(f"LST_ged against C2 ST, {len(d)} scenes {y0}-{y1}, gate RMSE < {gate} K")
    print(out.round(2).to_string())
    over = d[d.rmse_ged_vs_c2 >= gate]
    if len(over):
        print("\nScenes at or above the gate:")
        print(over[["scene", "date", "sensor", "n_px", "bias_ged_minus_c2", "rmse_ged_vs_c2"]].round(2)
              .to_string(index=False))
    print(f"\nWrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
