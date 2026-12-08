# Forecasting weekly store sales: baselines, global models and conformal intervals

Aranya Ghosh

## 1. Question

Retail forecasting papers often compare a new model against weak baselines
(last value, or a plain moving average). In practice the forecast a store
planner uses is "same week last year, adjusted for how we're trending",
which is much harder to beat. I wanted to know three things on a real,
public dataset:

1. Does a machine-learning model beat that growth-adjusted seasonal naive
   forecast at 1 to 8 weeks ahead, and if so, by how much and at which
   horizons?
2. Does it help to train one model across all stores (a global model)
   instead of one per store, and do macroeconomic covariates add anything?
3. Can the forecasts come with intervals whose coverage holds up out of
   sample, without assuming normal errors?

## 2. Data

The Kaggle "Walmart Dataset": weekly sales for 45 stores from 5 Feb 2010
to 26 Oct 2012 (143 weeks, no gaps, no missing values), with a holiday flag
and four regional covariates (temperature, fuel price, CPI, unemployment).
Details are in [data/README.md](../data/README.md).

![total sales](../results/figures/total_sales.png)

The series is dominated by the Thanksgiving and Christmas peaks; outside
November and December weekly totals move within roughly +/-10%. Store sizes
differ by about 8x, so a model that pools stores needs to work on a
relative scale.

One detail in the file matters later: the Christmas holiday flag is set on
the week ending 31 Dec 2010 / 30 Dec 2011, which is the week *after* the
sales peak.

## 3. Setup

### Forecast task

At an origin week `t`, forecast sales for every store at `t+h`,
`h = 1..8`. Each horizon is a separate (direct) model, not a recursive one,
so errors don't compound.

### Rolling-origin evaluation

- Test origins: weeks 95 to 134 (2 Dec 2011 to 31 Aug 2012), 40 origins.
  With 8 horizons and 45 stores this gives 14,400 forecasts per model, all
  with targets between 9 Dec 2011 and 26 Oct 2012.
- At every origin every model is refit from scratch on data up to `t`.
- Validation: before running the test, I compared a few LightGBM settings
  and YoY windows (4, 8, 13 weeks) on origins 72 to 94 (Jun to Nov 2011)
  and kept one setting. The test numbers were not used for any choice.
  Because horizons go up to 8 weeks, a few validation targets fall in
  December 2011 and overlap the first test targets.

### Features

All sales features are log sales minus a store "level" (log of the mean of
the 13 weeks up to `t`). Per (store, origin, horizon):

| group | features |
|---|---|
| recent | log sales at t, t-1, t-2, t-3; 4- and 52-week means; 13-week std |
| last year | log sales at t+h-52 and the weeks either side (t+h-53, t+h-51) |
| growth | YoY growth of the 4- and 8-week means |
| baseline | `base` = last year's value + 8-week YoY growth (the snaive_yoy forecast, in logs) |
| calendar | target ISO week, its sin/cos, target holiday flag |
| id | store (categorical, LightGBM only) |
| macro (optional) | temperature, fuel price, CPI, unemployment at `t`; 13-week change in fuel price |

The neighbouring weeks of last year are there because holidays drift: a
holiday that fell on a Friday one year lands on a Saturday the next and
moves into a different weekly bucket.

### Models

| name | description |
|---|---|
| `naive` | last observed week |
| `snaive` | same week last year |
| `snaive_yoy` | same week last year x (mean of last 8 weeks / mean of the same 8 weeks a year earlier) |
| `ridge_local` | ridge regression, one per store (alpha 10) |
| `ridge_global` | one ridge regression for all stores (alpha 1) |
| `lgbm_global` | LightGBM, all stores, predicts log sales relative to level |
| `lgbm_global_resid` | LightGBM, all stores, predicts log(actual / snaive_yoy) |
| `*_exog` | same as above with the macro covariates added |
| `combo` | geometric mean of `snaive_yoy` and `lgbm_global_resid` |

LightGBM: 400 trees, learning rate 0.03, 15 leaves, at least 20 rows per
leaf, 80% row and column subsampling, L1 objective (so it predicts the
median of the log ratio).

### Metrics

- WAPE = sum|y - yhat| / sum y over all stores and weeks. It weights big
  stores more, which matches how the business would see the error.
- MASE (Hyndman & Koehler, 2006), scaled per store by the in-sample MAE of
  the 52-week seasonal naive, computed on weeks before the first test
  origin. Below 1 means better than "same week last year".
- sMAPE, reported in `results/summary.csv` for completeness.
- Diebold-Mariano test (Diebold & Mariano, 1995) with the Harvey,
  Leybourne & Newbold (1997) small-sample correction. The loss series is the
  mean absolute percentage error across stores at each origin, compared
  against `snaive_yoy`, one test per horizon. The long-run variance uses a
  Bartlett kernel with h-1 lags because h-step forecasts from consecutive
  origins overlap.

## 4. Results

### Point forecasts

| model | WAPE | sMAPE | MASE |
|---|---|---|---|
| combo | 4.00% | 3.97% | 0.742 |
| lgbm_global_resid | 4.19% | 4.13% | 0.767 |
| snaive_yoy | 4.22% | 4.18% | 0.783 |
| lgbm_global_resid_exog | 4.23% | 4.18% | 0.776 |
| ridge_global_exog | 4.40% | 4.34% | 0.802 |
| lgbm_global | 4.45% | 4.34% | 0.812 |
| ridge_global | 4.52% | 4.44% | 0.822 |
| ridge_local | 5.48% | 5.26% | 0.965 |
| snaive | 5.64% | 6.10% | 1.046 |
| naive | 10.40% | 9.52% | 1.908 |

WAPE (%) by horizon:

| model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| combo | 4.01 | 4.17 | 4.16 | 4.01 | 3.87 | 3.76 | 3.92 | 4.10 |
| lgbm_global_resid | 3.93 | 4.21 | 4.34 | 4.54 | 4.14 | 4.00 | 4.10 | 4.24 |
| snaive_yoy | 4.43 | 4.47 | 4.33 | 4.11 | 4.02 | 4.00 | 4.11 | 4.23 |
| ridge_global_exog | 4.04 | 4.23 | 4.42 | 4.52 | 4.33 | 4.28 | 4.53 | 4.86 |
| lgbm_global | 4.37 | 4.81 | 4.92 | 4.74 | 4.34 | 4.11 | 4.07 | 4.23 |

![WAPE by horizon](../results/figures/wape_by_horizon.png)

Diebold-Mariano p-values against `snaive_yoy` (negative statistic = the
model has lower error):

| model | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |
|---|---|---|---|---|---|---|---|---|
| combo | 0.001 (-3.67) | 0.066 (-1.89) | 0.218 (-1.25) | 0.473 (-0.72) | 0.009 (-2.76) | 0.014 (-2.56) | 0.072 (-1.85) | 0.133 (-1.53) |
| lgbm_global_resid | 0.035 (-2.18) | 0.585 | 0.824 | 0.264 (+1.13) | 0.665 | 0.950 | 0.799 | 0.891 |
| ridge_global | 0.123 (-1.58) | 0.561 | 0.721 | 0.338 | 0.254 | 0.326 | 0.246 | 0.207 |
| lgbm_global | 0.748 | 0.419 | 0.343 | 0.387 | 0.592 | 0.803 | 0.892 | 0.979 |

The full table is in `results/dm_tests.csv`.

What I take from this:

1. The growth-adjusted seasonal naive is a hard baseline. It is 25% better
   than plain seasonal naive (WAPE 4.22% vs 5.64%) and beats a LightGBM
   model that has the same inputs but has to predict sales directly.

2. Reframing the target as a correction to the baseline is what makes
   LightGBM useful. `lgbm_global` and `lgbm_global_resid` have the same
   features; the only difference is the target. In logs the baseline is
   just a sum of two features, which a tree ensemble can only approximate
   with many splits. Giving it that sum as an offset leaves the model to
   learn the smaller corrections. Even so, the residual model only beats
   the baseline clearly at h = 1, where last week's sales tell you
   something the baseline doesn't know yet. At h = 4 it is slightly worse.

3. The combination is the best model overall and at 6 of the 8 horizons
   (the residual LightGBM wins at h = 1, global ridge at h = 2). Its
   h = 1 improvement survives a Bonferroni correction over 8 horizons
   (p = 0.001 < 0.05/8); h = 5 and 6 are significant at 5% before
   correction but not after. The two members make different mistakes
   (one is a fixed rule, the other is fit to recent data), which is the
   usual reason forecast combinations work (Bates & Granger, 1969).

4. Global beats local. The same ridge model is 21% worse in WAPE when
   fitted per store. Each store has only about 30 to 75 usable training rows
   depending on the origin and horizon, against 1,300 to 3,400 for the
   pooled model.
   This matches Montero-Manso & Hyndman (2021), who argue that global
   models are at least as expressive as local ones and much better when
   series are short.

5. The macro covariates don't earn their place. For LightGBM they make
   things slightly worse (4.23% vs 4.19%). For ridge they help a little
   (4.40% vs 4.52%) but not significantly. This is not too surprising: at
   forecast time only the current value is available, these series move
   slowly over an 8-week window, and their effect is mostly already in the
   store level.

### December 2011

The four December 2011 target weeks are where the models differ most.

![December errors](../results/figures/december_errors.png)

| target week | snaive_yoy | lgbm_global | lgbm_global_resid | ridge_global |
|---|---|---|---|---|
| 9 Dec | 4.3% | 4.0% | 3.1% | 2.6% |
| 16 Dec | 6.7% | 3.0% | 2.4% | 4.5% |
| 23 Dec | 8.0% | 12.6% | 4.4% | 3.5% |
| 30 Dec | 10.7% | 5.0% | 7.1% | 4.5% |

Two separate things go wrong for `snaive_yoy`:

- Total sales ran about 3 to 6% above the previous year through October
  and November 2011, then December came in at or below 2010. The growth
  factor carries the autumn trend into December and over-forecasts (the
  median store forecast was 3 to 7% too high for the first three weeks).
- Christmas Eve 2010 was a Friday, inside the week ending 24 Dec 2010.
  Christmas Eve 2011 was a Saturday, so it fell into the week ending
  30 Dec 2011. Year-on-year, the week of 23 Dec 2011 was 5% down and the
  week of 30 Dec was 14% up. A forecast that maps week to week cannot
  see this.

The models that get last year's neighbouring weeks as features handle the
shift much better. The plain LightGBM model is the odd one out on 23 Dec:
it seems to need the baseline offset to stay anchored at the peak.
Ridge is the best model in December, though it is behind for the rest of
the year. Four weeks is too little to build anything on, but it suggests
that a holiday-aware rule (or a regime switch for Nov-Dec) would be worth
trying.

### Feature importance

![feature importance](../results/figures/feature_importance.png)

For the residual LightGBM model, refit at the last test origin, the
baseline itself and the store id carry the most gain, followed by last
week's sales and the neighbouring weeks of last year. The holiday flag
contributes almost nothing (about 1% of gain), which fits with the flag
being on the wrong week for Christmas. (The `horizon` column is constant
inside each per-horizon model, so it has zero gain.)

### Prediction intervals

Intervals come from split conformal prediction (Vovk et al., 2005; Lei
et al., 2018) applied walk-forward. For the forecast at origin `t` and
horizon `h`, the calibration set is every earlier backtest error at the
same horizon whose target was already observed by `t`. The score is the
absolute log error, so intervals are multiplicative. An interval is only
produced once at least 135 calibration errors (3 origins x 45 stores) are
available, which means the first test weeks, including most of December,
have no interval and are left out of coverage.

| model | nominal | coverage | mean width (% of sales) |
|---|---|---|---|
| combo | 80% | 80.8% | 12.7% |
| combo | 95% | 93.6% | 23.6% |
| lgbm_global_resid | 80% | 82.9% | 13.8% |
| lgbm_global_resid | 95% | 94.6% | 24.7% |
| snaive_yoy | 80% | 81.8% | 13.8% |
| snaive_yoy | 95% | 94.1% | 25.1% |

![coverage](../results/figures/coverage.png)

Coverage is close to nominal on average. The combination's intervals are
the narrowest, which follows from its smaller errors. By horizon there is
a pattern: coverage is slightly above nominal at h = 1 to 4 and below at
h = 5 to 8 (92 to 93% for the 95% interval). Longer horizons start
producing intervals later, so their calibration sets are smaller and more
dominated by the quiet weeks of early 2012.

The usual conformal guarantee assumes exchangeable errors. Here the 45
errors at one origin are correlated (a national event moves all stores),
and errors drift over time, so the guarantee doesn't strictly hold. The
results suggest it holds well enough in practice for this data, but
adaptive methods such as ACI (Gibbs & Candes, 2021) would be the next
thing to try.

## 5. Limitations

- Short history. 143 weeks means two Christmases before the test, and the
  holiday analysis rests on four weeks.
- 40 origins limit the power of the DM tests, and errors from overlapping
  horizons are correlated, which the HAC variance only partly fixes.
- Hyperparameters were chosen with a small, coarse search on one
  validation window. A nested rolling validation would be more careful.
- Store totals only. The original competition data has 81 departments per
  store; that version would give global models much more to learn from.
- No markdown (promotion) data. The store-level file doesn't include it,
  and promotions drive much of the week-to-week variation.

## 6. Reproducing

```
pip install -e ".[dev]"
pytest -q
python scripts/run_experiments.py
python scripts/make_figures.py
```

LightGBM is seeded, so reruns give the same numbers on the same platform.
The full run takes about 7 minutes on a laptop CPU.

## References

- Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts.
  Operational Research Quarterly, 20(4), 451-468.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy.
  Journal of Business & Economic Statistics, 13(3), 253-263.
- Gibbs, I., & Candes, E. (2021). Adaptive conformal inference under
  distribution shift. NeurIPS 34.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. International Journal of Forecasting,
  13(2), 281-291.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of
  forecast accuracy. International Journal of Forecasting, 22(4), 679-688.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L.
  (2018). Distribution-free predictive inference for regression. Journal
  of the American Statistical Association, 113(523), 1094-1111.
- Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms
  for forecasting groups of time series: Locality and globality.
  International Journal of Forecasting, 37(4), 1632-1653.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in a
  Random World. Springer.
