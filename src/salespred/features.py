"""Feature construction for direct multi-horizon forecasting.

One training row = (store, forecast origin t, horizon h). Everything in the
row is computed from weeks <= t, except calendar facts about the target week
(week of year, holiday flag), which are known in advance.

All sales features are logs taken relative to a per-store "level" (log of the
mean of the last 13 weeks before the origin). That puts a $300k store and a
$3M store on the same scale, which is what lets one global model learn from
all 45 stores at once. The model predicts log(y[t+h]) - level, and we add the
level back afterwards.
"""
import numpy as np
import pandas as pd

from .data import EXOG_COLS, Panel

# need 52 weeks of history plus a few extra for the year-ago comparison window
MIN_ORIGIN = 59
LEVEL_WINDOW = 13


def _level(logy, t):
    return np.log(np.exp(logy[t - LEVEL_WINDOW + 1 : t + 1]).mean(axis=0))


def origin_features(panel: Panel, t: int, h: int, use_exog: bool = False):
    """Features for every store at origin t, horizon h. Returns (X, level)."""
    if t < MIN_ORIGIN:
        raise ValueError(f"origin {t} is too early, need t >= {MIN_ORIGIN}")
    if not 1 <= h <= 51:
        raise ValueError("horizon must be between 1 and 51 weeks")

    logy = np.log(panel.sales)
    lvl = _level(logy, t)
    target = t + h
    f = {}

    # recent history
    for k in range(4):
        f[f"lag_{k}"] = logy[t - k] - lvl
    f["mean_4"] = np.log(panel.sales[t - 3 : t + 1].mean(axis=0)) - lvl
    f["mean_52"] = np.log(panel.sales[t - 51 : t + 1].mean(axis=0)) - lvl
    f["std_13"] = logy[t - 12 : t + 1].std(axis=0)

    # same week last year, plus its neighbours. Holidays like Thanksgiving
    # drift by a day or two each year so the peak can land a week off.
    for off in (-1, 0, 1):
        f[f"yago_{off:+d}"] = logy[target - 52 + off] - lvl

    # year-over-year growth over the last 4 and 8 weeks
    for w in (4, 8):
        f[f"yoy_{w}"] = (
            np.log(panel.sales[t - w + 1 : t + 1].mean(axis=0))
            - np.log(panel.sales[t - w - 51 : t - 51].mean(axis=0))
        )
    # log of the growth-adjusted seasonal naive forecast (same as the
    # SeasonalNaiveYoY model). Models can learn a correction on top of it.
    f["base"] = f["yago_+0"] + f["yoy_8"]

    # calendar facts about the target week
    tdate = panel.dates[target] if target < panel.n_weeks else panel.dates[-1] + pd.Timedelta(weeks=target - panel.n_weeks + 1)
    woy = int(tdate.isocalendar().week)
    n = panel.n_stores
    f["target_woy"] = np.full(n, woy)
    f["woy_sin"] = np.full(n, np.sin(2 * np.pi * woy / 52.18))
    f["woy_cos"] = np.full(n, np.cos(2 * np.pi * woy / 52.18))
    f["target_holiday"] = panel.holiday[target] if target < panel.n_weeks else np.zeros(n, int)
    f["horizon"] = np.full(n, h)
    f["store"] = panel.stores

    if use_exog:
        # only the last observed value - we don't get to see future CPI
        for c in EXOG_COLS:
            f[c] = panel.exog[c][t]
        f["fuel_chg_13"] = panel.exog["fuel_price"][t] - panel.exog["fuel_price"][t - 13]

    X = pd.DataFrame(f)
    X["store"] = pd.Categorical(X["store"], categories=panel.stores)
    return X, lvl


def build_training_set(panel: Panel, last_origin: int, h: int, use_exog=False):
    """Stack rows for all origins s where the target s+h is observed by last_origin."""
    Xs, ys = [], []
    logy = np.log(panel.sales)
    for s in range(MIN_ORIGIN, last_origin - h + 1):
        X, lvl = origin_features(panel, s, h, use_exog)
        Xs.append(X)
        ys.append(logy[s + h] - lvl)
    if not Xs:
        raise ValueError("no training rows - last_origin too early for this horizon")
    X = pd.concat(Xs, ignore_index=True)
    return X, np.concatenate(ys)
