from salespred.data import EXOG_COLS


def test_shape(panel):
    assert panel.n_stores == 45
    assert panel.n_weeks == 143
    assert panel.sales.shape == (143, 45)
    assert set(panel.exog) == set(EXOG_COLS)


def test_dates_are_weekly_fridays(panel):
    assert (panel.dates.dayofweek == 4).all()
    assert (panel.dates[1:] - panel.dates[:-1]).days.unique().tolist() == [7]


def test_holiday_flag_same_for_every_store(panel):
    assert (panel.holiday == panel.holiday[:, [0]]).all()
    assert panel.holiday[:, 0].sum() == 10
