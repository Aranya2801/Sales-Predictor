"""Error metrics and the Diebold-Mariano test."""
import numpy as np
from scipy import stats


def wape(y, yhat):
    """Weighted absolute percentage error: sum|e| / sum|y|."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / np.abs(y).sum()


def smape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.mean(2 * np.abs(y - yhat) / (np.abs(y) + np.abs(yhat)))


def seasonal_scale(sales, end, m=52):
    """In-sample MAE of the seasonal naive forecast for each store, using
    weeks before `end`. Denominator for MASE."""
    s = sales[:end]
    return np.abs(s[m:] - s[:-m]).mean(axis=0)


def mase(y, yhat, scale):
    return np.mean(np.abs(np.asarray(y) - np.asarray(yhat)) / scale)


def diebold_mariano(loss_a, loss_b, h=1):
    """DM test that model A and B have equal expected loss.

    loss_a, loss_b: one loss value per forecast origin (already averaged over
    stores). Uses a Newey-West (Bartlett kernel) variance with h-1 lags,
    which unlike the plain rectangular window can't go negative, and the Harvey,
    Leybourne & Newbold (1997) small-sample correction. Negative statistic
    means A has lower loss. Returns (stat, two-sided p-value).
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma0 = dc @ dc / n
    var = gamma0
    for k in range(1, h):
        if k >= n:
            break
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var / n)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * correction
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p
