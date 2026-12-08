import numpy as np
import pandas as pd

from salespred.conformal import conformal_quantile, coverage_table, walk_forward_intervals


def test_quantile_finite_sample():
    s = np.arange(1, 20)  # 19 scores
    # (n+1)(1-0.1) = 18 -> 18th smallest
    assert conformal_quantile(s, 0.1) == 18
    assert conformal_quantile(s[:5], 0.05) == np.inf


def fake_backtest(n_origins=60, n_stores=30, h_max=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_origins):
        for h in range(1, h_max + 1):
            y = rng.uniform(5e5, 2e6, n_stores)
            yhat = y * np.exp(rng.normal(0, 0.05 * h, n_stores))
            rows.append(pd.DataFrame({"model": "m", "origin": t, "h": h,
                                      "store": np.arange(n_stores), "y": y, "yhat": yhat}))
    return pd.concat(rows, ignore_index=True)


def test_coverage_close_to_nominal_on_iid_errors():
    iv = walk_forward_intervals(fake_backtest(), min_calib=100)
    cov = coverage_table(iv)
    for _, r in cov.iterrows():
        assert abs(r.coverage - r.nominal) < 0.04


def test_intervals_widen_with_horizon():
    cov = coverage_table(walk_forward_intervals(fake_backtest(), min_calib=100))
    w = cov[cov.nominal == 0.95].set_index("h").rel_width
    assert w.is_monotonic_increasing


def test_interval_only_uses_past_errors():
    res = fake_backtest()
    a = walk_forward_intervals(res, min_calib=100)
    # wreck the errors of late origins; intervals at early origins must not move
    res2 = res.copy()
    late = res2.origin >= 40
    res2.loc[late, "yhat"] = res2.loc[late, "y"] * 3
    b = walk_forward_intervals(res2, min_calib=100)
    key = ["h", "origin", "store"]
    a, b = a.set_index(key).sort_index(), b.set_index(key).sort_index()
    early = a.index.get_level_values("origin") < 40
    pd.testing.assert_series_equal(a.loc[early, "hi_0.05"], b.loc[early, "hi_0.05"])
