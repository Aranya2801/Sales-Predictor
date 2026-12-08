import numpy as np

from salespred.backtest import add_combination, run_backtest, summarise
from salespred.models import Naive, SeasonalNaive


def test_backtest_and_combination(panel):
    res = run_backtest(panel, [Naive(), SeasonalNaive()], [100, 110], [1, 2], verbose=False)
    assert len(res) == 2 * 2 * 2 * panel.n_stores
    res = add_combination(res, ["naive", "snaive"], "c")
    c = res[res.model == "c"].sort_values(["origin", "h", "store"])
    a = res[res.model == "naive"].sort_values(["origin", "h", "store"])
    b = res[res.model == "snaive"].sort_values(["origin", "h", "store"])
    np.testing.assert_allclose(c.yhat.values, np.sqrt(a.yhat.values * b.yhat.values))
    s = summarise(res, panel, 100)
    assert set(s.index) == {"naive", "snaive", "c"}
    assert (s.WAPE > 0).all()


def test_backtest_skips_targets_past_the_end(panel):
    res = run_backtest(panel, [Naive()], [140], [1, 2, 3], verbose=False)
    assert sorted(res.h.unique()) == [1, 2]
