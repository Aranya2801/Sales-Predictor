import numpy as np

from salespred.metrics import diebold_mariano, mase, smape, wape


def test_wape():
    assert wape([100, 200], [110, 170]) == 40 / 300


def test_smape_bounds():
    assert smape([1, 2], [1, 2]) == 0
    assert np.isclose(smape([1], [0]), 2.0)


def test_mase_scale():
    assert mase([10, 20], [12, 18], scale=np.array([2, 2])) == 1.0


def test_dm_detects_a_clear_difference():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.03, 0.05, 60)
    stat, p = diebold_mariano(base - 0.01, base + rng.normal(0, 0.002, 60), h=1)
    assert stat < 0 and p < 0.01


def test_dm_is_antisymmetric():
    rng = np.random.default_rng(2)
    a, b = rng.uniform(size=40), rng.uniform(size=40)
    s1, p1 = diebold_mariano(a, b, h=3)
    s2, p2 = diebold_mariano(b, a, h=3)
    assert np.isclose(s1, -s2) and np.isclose(p1, p2)


def test_dm_no_difference_gives_large_p():
    rng = np.random.default_rng(3)
    a = rng.uniform(size=200)
    b = a + rng.normal(0, 0.05, 200)
    _, p = diebold_mariano(a, b)
    assert p > 0.05
