"""Prediction intervals by split conformal prediction, run walk-forward.

The point forecasts already come from a rolling backtest, so for every
origin we have honest out-of-sample errors from earlier origins. At origin t
the interval for horizon h is built from the log-errors of all earlier
forecasts at that horizon whose targets were already observed by t
(origin + h <= t). No forecast is ever calibrated with information from its
own future.

Errors are taken on the log scale, so the interval is multiplicative:
[yhat * exp(-q), yhat * exp(q)]. That suits sales data, where a store doing
$2M a week has bigger absolute errors than one doing $300k.
"""
import numpy as np
import pandas as pd


def conformal_quantile(scores, alpha):
    """Finite-sample corrected (1 - alpha) quantile of nonconformity scores."""
    scores = np.sort(np.asarray(scores))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return scores[k - 1]


def walk_forward_intervals(res, alphas=(0.2, 0.05), min_calib=135):
    """Add lo/hi columns to a backtest table for a single model.

    min_calib: minimum number of calibration errors before an interval is
    produced (135 = 3 origins x 45 stores). Earlier rows get NaN and are
    left out of coverage numbers.
    """
    if res["model"].nunique() != 1:
        raise ValueError("pass the rows of one model at a time")
    res = res.sort_values(["h", "origin", "store"]).copy()
    res["score"] = np.abs(np.log(res["y"] / res["yhat"]))
    for a in alphas:
        res[f"lo_{a}"] = np.nan
        res[f"hi_{a}"] = np.nan

    for h, g in res.groupby("h"):
        for t in sorted(g["origin"].unique()):
            calib = g.loc[g["origin"] + h <= t, "score"]
            if len(calib) < min_calib:
                continue
            idx = g.index[g["origin"] == t]
            for a in alphas:
                q = conformal_quantile(calib, a)
                res.loc[idx, f"lo_{a}"] = res.loc[idx, "yhat"] * np.exp(-q)
                res.loc[idx, f"hi_{a}"] = res.loc[idx, "yhat"] * np.exp(q)
    return res.drop(columns="score")


def coverage_table(res, alphas=(0.2, 0.05)):
    rows = []
    for a in alphas:
        ok = res[f"lo_{a}"].notna()
        r = res[ok]
        inside = (r.y >= r[f"lo_{a}"]) & (r.y <= r[f"hi_{a}"])
        width = (r[f"hi_{a}"] - r[f"lo_{a}"]) / r.y
        by_h = pd.DataFrame({"h": r.h, "inside": inside, "width": width}).groupby("h").mean()
        by_h["nominal"] = 1 - a
        by_h["n"] = r.groupby("h").size()
        rows.append(by_h.reset_index())
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"inside": "coverage", "width": "rel_width"})
