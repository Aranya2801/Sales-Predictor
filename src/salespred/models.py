"""Forecasters.

Every model has the same interface: forecast(panel, t, h) returns predicted
weekly sales for all stores for week t+h, using only data up to week t.
Models that learn something refit from scratch at each call; the data is
small enough that this takes well under a second for the linear models and
a second or two for LightGBM.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_training_set, origin_features

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - CI installs it, but keep it optional
    lgb = None


class Naive:
    name = "naive"

    def forecast(self, panel, t, h):
        return panel.sales[t].copy()


class SeasonalNaive:
    """Same week last year."""
    name = "snaive"

    def forecast(self, panel, t, h):
        return panel.sales[t + h - 52].copy()


class SeasonalNaiveYoY:
    """Same week last year, scaled by recent year-over-year growth.

    This is the baseline a store planner would actually use, and it turns
    out to be hard to beat.
    """
    def __init__(self, window=8):
        self.window = window
        self.name = "snaive_yoy" if window == 8 else f"snaive_yoy{window}"

    def forecast(self, panel, t, h):
        w = self.window
        recent = panel.sales[t - w + 1 : t + 1].mean(axis=0)
        year_ago = panel.sales[t - w - 51 : t - 51].mean(axis=0)
        return panel.sales[t + h - 52] * recent / year_ago


# columns that are fine for a linear model (no raw ids or week numbers)
LINEAR_DROP = ["store", "target_woy", "horizon"]


class GlobalRidge:
    """One ridge regression across all stores."""

    def __init__(self, alpha=1.0, use_exog=False):
        self.alpha = alpha
        self.use_exog = use_exog
        self.name = "ridge_global" + ("_exog" if use_exog else "")

    def forecast(self, panel, t, h):
        X, y = build_training_set(panel, t, h, self.use_exog)
        Xt, lvl = origin_features(panel, t, h, self.use_exog)
        model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        model.fit(X.drop(columns=LINEAR_DROP), y)
        return np.exp(model.predict(Xt.drop(columns=LINEAR_DROP)) + lvl)


class LocalRidge:
    """A separate ridge model per store, same features. Used for the
    global-vs-local comparison."""

    name = "ridge_local"

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def forecast(self, panel, t, h):
        X, y = build_training_set(panel, t, h)
        Xt, lvl = origin_features(panel, t, h)
        out = np.empty(panel.n_stores)
        for i, s in enumerate(panel.stores):
            m = (X["store"] == s).to_numpy()
            model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
            model.fit(X.loc[m].drop(columns=LINEAR_DROP), y[m])
            out[i] = model.predict(Xt.iloc[[i]].drop(columns=LINEAR_DROP))[0]
        return np.exp(out + lvl)


LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


class GlobalLGBM:
    """LightGBM trained on all stores.

    residual=True makes the model predict the log-ratio between the actual
    sales and the growth-adjusted seasonal naive forecast, instead of
    predicting sales from scratch. Trees are bad at adding two features
    together, and that sum is most of the signal here.
    """

    def __init__(self, use_exog=False, residual=False, seed=0, **params):
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        self.use_exog = use_exog
        self.residual = residual
        self.params = {**LGB_PARAMS, **params, "random_state": seed}
        self.name = "lgbm_global" + ("_resid" if residual else "") + ("_exog" if use_exog else "")
        self.last_model = None

    def forecast(self, panel, t, h):
        X, y = build_training_set(panel, t, h, self.use_exog)
        Xt, lvl = origin_features(panel, t, h, self.use_exog)
        off_train = X["base"].to_numpy() if self.residual else 0.0
        off_test = Xt["base"].to_numpy() if self.residual else 0.0
        model = lgb.LGBMRegressor(objective="l1", **self.params)
        model.fit(X, y - off_train)
        self.last_model = model
        return np.exp(model.predict(Xt) + off_test + lvl)


class Combination:
    """Geometric mean of several models' forecasts."""

    def __init__(self, models, name=None):
        self.models = models
        self.name = name or "combo(" + "+".join(m.name for m in models) + ")"

    def forecast(self, panel, t, h):
        logs = [np.log(m.forecast(panel, t, h)) for m in self.models]
        return np.exp(np.mean(logs, axis=0))


def default_models(include_exog=True):
    models = [Naive(), SeasonalNaive(), SeasonalNaiveYoY(), LocalRidge(), GlobalRidge()]
    if include_exog:
        models.append(GlobalRidge(use_exog=True))
    if lgb is not None:
        models += [GlobalLGBM(), GlobalLGBM(residual=True)]
        if include_exog:
            models.append(GlobalLGBM(residual=True, use_exog=True))
    return models
