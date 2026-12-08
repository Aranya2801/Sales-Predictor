"""Runs the full evaluation and writes everything under results/.

    python scripts/run_experiments.py            # full run, ~5 min on a laptop
    python scripts/run_experiments.py --quick    # every 4th origin, for checking

Outputs
    results/backtest.csv.gz        every forecast (model, origin, h, store)
    results/summary.csv            overall WAPE / sMAPE / MASE per model
    results/by_horizon.csv         WAPE per model and horizon
    results/holiday_split.csv      WAPE on Nov-Dec target weeks vs the rest
    results/dm_tests.csv           Diebold-Mariano tests vs snaive_yoy
    results/conformal.csv          interval coverage and width per horizon
    results/feature_importance.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salespred import Panel, load_walmart  # noqa: E402
from salespred.backtest import add_combination, per_origin_loss, run_backtest, summarise  # noqa: E402
from salespred.conformal import coverage_table, walk_forward_intervals  # noqa: E402
from salespred.metrics import diebold_mariano  # noqa: E402
from salespred.models import default_models  # noqa: E402

# Test window: origins from week 95 (2011-12-02) to week 134 (2012-09-28),
# so every target falls between Dec 2011 and the end of the data.
# Weeks 72-94 were used as a validation window for picking the LightGBM
# settings and the YoY window; they are not part of the test.
TEST_ORIGINS = range(95, 135)
HORIZONS = range(1, 9)
BASELINE = "snaive_yoy"
COMBO = "combo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    origins = TEST_ORIGINS[::4] if args.quick else TEST_ORIGINS

    panel = Panel(load_walmart())
    print(f"{panel.n_stores} stores, {panel.n_weeks} weeks "
          f"({panel.dates[0].date()} to {panel.dates[-1].date()})")
    print(f"test origins {origins[0]}..{origins[-1]} "
          f"({panel.dates[origins[0]].date()} to {panel.dates[origins[-1]].date()})")

    models = default_models()
    res = run_backtest(panel, models, origins, HORIZONS)
    res = add_combination(res, [BASELINE, "lgbm_global_resid"], COMBO)
    res.to_csv(out / "backtest.csv.gz", index=False)

    first = origins[0]
    summary = summarise(res, panel, first).sort_values("WAPE")
    summary.to_csv(out / "summary.csv", float_format="%.5f")
    print("\nOverall\n", summary.round(4))

    by_h = summarise(res, panel, first, by=("model", "h"))["WAPE"].unstack()
    by_h.to_csv(out / "by_horizon.csv", float_format="%.5f")

    res["season"] = np.where(res.target_date.dt.month.isin([11, 12]), "nov_dec", "rest")
    hol = summarise(res, panel, first, by=("model", "season"))["WAPE"].unstack()
    hol.to_csv(out / "holiday_split.csv", float_format="%.5f")
    print("\nWAPE by season\n", hol.round(4))

    # DM tests against the growth-adjusted seasonal naive, per horizon
    rows = []
    for m in res.model.unique():
        if m == BASELINE:
            continue
        for h in HORIZONS:
            la = per_origin_loss(res, m, h)
            lb = per_origin_loss(res, BASELINE, h)
            stat, p = diebold_mariano(la.values, lb.reindex(la.index).values, h=h)
            rows.append({"model": m, "h": h, "mean_ape": la.mean(),
                         "baseline_ape": lb.mean(), "dm_stat": stat, "p_value": p})
    dm = pd.DataFrame(rows)
    dm.to_csv(out / "dm_tests.csv", index=False, float_format="%.5f")

    # conformal intervals for the combination and for the baseline
    cov = []
    for m in [COMBO, BASELINE, "lgbm_global_resid"]:
        iv = walk_forward_intervals(res[res.model == m])
        c = coverage_table(iv)
        c.insert(0, "model", m)
        cov.append(c)
        if m == COMBO:
            iv.to_csv(out / "intervals_combo.csv.gz", index=False)
    cov = pd.concat(cov, ignore_index=True)
    cov.to_csv(out / "conformal.csv", index=False, float_format="%.4f")
    print("\nConformal coverage (averaged over horizons)\n",
          cov.groupby(["model", "nominal"])[["coverage", "rel_width"]].mean().round(3))

    # feature importance of the residual LightGBM, refit at the last origin
    lgbm = next(m for m in models if m.name == "lgbm_global_resid")
    imp = []
    for h in (1, 4, 8):
        lgbm.forecast(panel, origins[-1], h)
        booster = lgbm.last_model.booster_
        gain = booster.feature_importance("gain")
        imp.append(pd.Series(gain / gain.sum(), index=booster.feature_name(), name=f"h{h}"))
    pd.concat(imp, axis=1).sort_values("h1", ascending=False).to_csv(
        out / "feature_importance.csv", float_format="%.4f")
    print("\ndone, results in", out)


if __name__ == "__main__":
    main()
