import copy

import numpy as np
import pytest

from salespred import Panel, load_walmart


@pytest.fixture(scope="session")
def panel():
    return Panel(load_walmart())


@pytest.fixture
def scrambled_future(panel):
    """Return a function that copies the panel and replaces everything after
    week t with garbage. Anything computed at origin t must not change."""
    def make(t):
        p = copy.deepcopy(panel)
        rng = np.random.default_rng(0)
        p.sales[t + 1:] = rng.uniform(1e5, 5e6, size=p.sales[t + 1:].shape)
        for c in p.exog:
            p.exog[c][t + 1:] = rng.normal(size=p.exog[c][t + 1:].shape)
        return p
    return make
