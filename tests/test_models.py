import numpy as np
import pytest

from salespred.models import (Combination, GlobalLGBM, GlobalRidge, LocalRidge, Naive,
                              SeasonalNaive, SeasonalNaiveYoY, lgb)

T, H = 100, 3


def test_seasonal_naive_is_last_year(panel):
    np.testing.assert_array_equal(SeasonalNaive().forecast(panel, T, H), panel.sales[T + H - 52])


def test_yoy_with_no_growth_equals_seasonal_naive(panel):
    import copy
    p = copy.deepcopy(panel)
    # make the year-ago window identical to the recent window
    p.sales[T - 8 - 51:T - 51] = p.sales[T - 7:T + 1]
    np.testing.assert_allclose(SeasonalNaiveYoY().forecast(p, T, H), p.sales[T + H - 52])


models = [Naive(), SeasonalNaive(), SeasonalNaiveYoY(), GlobalRidge(), GlobalRidge(use_exog=True), LocalRidge()]
if lgb is not None:
    models += [GlobalLGBM(n_estimators=50), GlobalLGBM(residual=True, n_estimators=50)]


@pytest.mark.parametrize("model", models, ids=lambda m: m.name)
def test_no_leakage(model, panel, scrambled_future):
    a = model.forecast(panel, T, H)
    b = model.forecast(scrambled_future(T), T, H)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("model", models, ids=lambda m: m.name)
def test_forecasts_are_sane(model, panel):
    f = model.forecast(panel, T, H)
    assert f.shape == (panel.n_stores,)
    assert np.isfinite(f).all() and (f > 0).all()
    # nothing should be off by more than a factor of 2 on a normal week
    ratio = f / panel.sales[T + H]
    assert (ratio > 0.5).all() and (ratio < 2).all()


def test_combination_is_geometric_mean(panel):
    a, b = Naive(), SeasonalNaive()
    c = Combination([a, b]).forecast(panel, T, H)
    np.testing.assert_allclose(c, np.sqrt(a.forecast(panel, T, H) * b.forecast(panel, T, H)))
