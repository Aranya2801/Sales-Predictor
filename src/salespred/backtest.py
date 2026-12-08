"""Rolling-origin evaluation.

For each origin t in `origins` and each horizon h, every model is refit on
data up to week t and asked for week t+h. Nothing after t is ever visible to
the model. The result is a long table with one row per
(model, origin, horizon, store).
"""
import time

import numpy as np
import pandas as pd

from .metrics import mase, seasonal_scale, smape, wape


def run_backtest(panel, models, origins, horizons, verbose=True):
    rows = []
    for model in models:
        t0 = time.time()
        for t in origins:
            for h in horizons:
                if t + h >= panel.n_weeks:
                    continue
                yhat = model.forecast(panel, t, h)
                rows.append(pd.DataFrame({
                    "model": model.name,
                    "origin": t,
                    "h": h,
                    "store": panel.stores,
                    "target_date": panel.dates[t + h],
                    "holiday": panel.holiday[t + h],
                    "y": panel.sales[t + h],
                    "yhat": yhat,
                }))
        if verbose:
            print(f"  {model.name:<20s} {time.time() - t0:6.1f}s")
    return pd.concat(rows, ignore_index=True)


def add_combination(res, members, name):
    """Geometric-mean combination built from rows that are already in the
    backtest table, so the member models don't have to be refit."""
    key = ["origin", "h", "store"]
    parts = [res[res.model == m].set_index(key) for m in members]
    combo = parts[0].copy()
    combo["yhat"] = np.exp(np.mean([np.log(p["yhat"].reindex(combo.index)) for p in parts], axis=0))
    combo["model"] = name
    return pd.concat([res, combo.reset_index()[res.columns]], ignore_index=True)


def summarise(res, panel, first_origin, by=("model",)):
    """WAPE / sMAPE / MASE grouped by the given columns. The MASE scale uses
    only weeks before the first test origin."""
    scale = pd.Series(seasonal_scale(panel.sales, first_origin + 1), index=panel.stores)
    res = res.assign(scale=res["store"].map(scale))
    out = res.groupby(list(by)).apply(
        lambda g: pd.Series({
            "WAPE": wape(g.y, g.yhat),
            "sMAPE": smape(g.y, g.yhat),
            "MASE": mase(g.y, g.yhat, g.scale),
            "n": len(g),
        }),
        include_groups=False,
    )
    out["n"] = out["n"].astype(int)
    return out


def per_origin_loss(res, model, h):
    """Mean absolute percentage error per origin, for the DM test."""
    g = res[(res.model == model) & (res.h == h)]
    ape = (g.y - g.yhat).abs() / g.y
    return ape.groupby(g.origin).mean().sort_index()
