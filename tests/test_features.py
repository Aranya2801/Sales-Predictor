import numpy as np
import pandas as pd
import pytest

from salespred.features import MIN_ORIGIN, build_training_set, origin_features


def test_origin_features_ignore_the_future(panel, scrambled_future):
    t, h = 100, 4
    p2 = scrambled_future(t)
    a, la = origin_features(panel, t, h, use_exog=True)
    b, lb = origin_features(p2, t, h, use_exog=True)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(la, lb)


def test_training_set_ignores_the_future(panel, scrambled_future):
    t, h = 90, 3
    p2 = scrambled_future(t)
    Xa, ya = build_training_set(panel, t, h)
    Xb, yb = build_training_set(p2, t, h)
    pd.testing.assert_frame_equal(Xa, Xb)
    np.testing.assert_allclose(ya, yb)


def test_training_targets_are_observed(panel):
    t, h = 80, 5
    X, y = build_training_set(panel, t, h)
    n_origins = t - h - MIN_ORIGIN + 1
    assert len(X) == n_origins * panel.n_stores
    # last block of rows has origin t-h, so its target is week t exactly
    logy = np.log(panel.sales)
    last = slice(len(y) - panel.n_stores, len(y))
    _, lvl = origin_features(panel, t - h, h)
    np.testing.assert_allclose(y[last], logy[t] - lvl)


def test_lag_and_seasonal_values(panel):
    t, h = 100, 2
    X, lvl = origin_features(panel, t, h)
    logy = np.log(panel.sales)
    np.testing.assert_allclose(X["lag_0"] + lvl, logy[t])
    np.testing.assert_allclose(X["lag_3"] + lvl, logy[t - 3])
    np.testing.assert_allclose(X["yago_+0"] + lvl, logy[t + h - 52])


def test_level_puts_stores_on_one_scale(panel):
    X, _ = origin_features(panel, 100, 1)
    # raw sales differ by ~8x across stores, relative features should not
    assert panel.sales[100].max() / panel.sales[100].min() > 5
    assert X["lag_0"].abs().max() < 0.5


def test_store_categories_match_between_train_and_test(panel):
    X, _ = build_training_set(panel, 90, 1)
    Xt, _ = origin_features(panel, 90, 1)
    assert list(X["store"].cat.categories) == list(Xt["store"].cat.categories)


def test_too_early_origin_raises(panel):
    with pytest.raises(ValueError):
        origin_features(panel, MIN_ORIGIN - 1, 1)
