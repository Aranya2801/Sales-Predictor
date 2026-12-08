# Sales Predictor

Forecasting weekly sales for 45 Walmart stores, 1 to 8 weeks ahead, with
prediction intervals that are checked against what actually happened.

I started this wanting to see whether a gradient-boosted model actually
beats the obvious thing a store planner would do: take the same week last
year and scale it by how the store has been trending. On this data the
honest answer is "barely, and not at every horizon". What does work
better than either one alone is averaging the two. The full write-up is in
[docs/REPORT.md](docs/REPORT.md).

![test error by horizon](results/figures/wape_by_horizon.png)

## Results

Test window: 40 forecast origins from 2 Dec 2011 to 31 Aug 2012, every
horizon from 1 to 8 weeks, all 45 stores (14,400 forecasts per model).
Every model is refit at every origin using only data up to that week.

| model | WAPE | MASE | WAPE Nov-Dec | WAPE rest of year |
|---|---|---|---|---|
| combination (snaive_yoy + LightGBM residual) | **4.00%** | **0.742** | 6.23% | **3.91%** |
| LightGBM, residual on snaive_yoy | 4.19% | 0.767 | 4.68% | 4.17% |
| seasonal naive x YoY growth (`snaive_yoy`) | 4.22% | 0.783 | 8.23% | 4.05% |
| LightGBM residual + macro covariates | 4.23% | 0.776 | 4.74% | 4.21% |
| ridge, global, + macro covariates | 4.40% | 0.802 | **3.88%** | 4.42% |
| LightGBM, global, plain target | 4.45% | 0.812 | 7.48% | 4.33% |
| ridge, global | 4.52% | 0.822 | 3.92% | 4.54% |
| ridge, one model per store | 5.48% | 0.965 | 9.80% | 5.30% |
| seasonal naive | 5.64% | 1.046 | 7.88% | 5.55% |
| naive (last week) | 10.40% | 1.908 | 24.92% | 9.80% |

WAPE is total absolute error divided by total sales. MASE is scaled by the
in-sample error of the seasonal naive forecast, so anything under 1 beats
"same week last year". The Nov-Dec column only covers four December weeks
(the test window starts in December 2011), so treat it as a case study and
not a stable estimate.

Main findings:

- The YoY-scaled seasonal naive is a strong baseline. A LightGBM model fed the
  same information and asked to predict sales directly loses to it (4.45% vs
  4.22%).
- Asking LightGBM to predict the *correction* to that baseline instead of
  sales from scratch fixes most of the gap. Trees are poor at adding two
  features together, and "last year x growth" is exactly that sum in logs.
- Pooling all 45 stores into one model matters a lot. The same ridge
  regression trained per store is about 20% worse, since each store only
  has around 40 usable training weeks.
- CPI, fuel price, unemployment and temperature don't help. With only the
  last observed value available at forecast time, they add noise to
  LightGBM and give ridge a small gain that is not significant.
- Conformal intervals built walk-forward from past errors land close to
  nominal: 80.8% coverage for an 80% interval and 93.6% for 95%, with the
  95% interval about +/-12% of sales wide.
- The seasonal baseline has a bad December 2011. Stores were growing about
  5% year on year through October and November, then December came in flat,
  so the growth factor over-forecasts. On top of that, Christmas Eve moved
  from a Friday (2010) to a Saturday (2011), which pushes part of the peak
  into the following weekly bucket. Models that also see the weeks either
  side of last year's week cope much better.

![intervals for store 20](results/figures/intervals_store20.png)

## Running it

Needs Python 3.10 or newer. The dataset is in the repo, so nothing has to
be downloaded.

Windows (PowerShell):

```powershell
git clone https://github.com/Aranya2801/Sales-Predictor.git
cd Sales-Predictor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[app,dev]"

pytest -q                                # 41 tests, a few seconds
python scripts/run_experiments.py        # full backtest, ~7 min
python scripts/make_figures.py
streamlit run app/dashboard.py
```

Linux / macOS: same, but activate with `source .venv/bin/activate`.

`run_experiments.py --quick` uses every 4th origin and finishes in under
two minutes, which is handy when changing code. The results in `results/`
are from the full run.

## What's in here

```
data/raw/                  the dataset (see data/README.md)
src/salespred/
    data.py                loading + checks, wide (weeks x stores) view
    features.py            per-origin features, all relative to store level
    models.py              baselines, ridge, LightGBM, combination
    backtest.py            rolling-origin evaluation and summaries
    conformal.py           walk-forward split-conformal intervals
    metrics.py             WAPE, sMAPE, MASE, Diebold-Mariano test
scripts/
    run_experiments.py     produces everything in results/
    make_figures.py
app/dashboard.py           Streamlit app: 8-week forecast per store + backtest view
tests/                     includes leakage tests (see below)
results/                   CSVs and figures from the last full run
docs/REPORT.md             method, results, limitations
```

## How the evaluation avoids leakage

This was the part I spent the most time on, because it's easy to get a
great-looking number by accident with time series.

- Each forecast at origin `t` refits the model on rows whose targets are at
  or before week `t`. There is no single train/test split.
- Features only use weeks up to `t`. The exceptions are calendar facts
  about the target week (week of year, the holiday flag), which are known
  in advance.
- Macro covariates use the value at `t`, not the value at the target week.
  Using future CPI would be cheating.
- The tests check this directly: they overwrite every week after `t` with
  random numbers and assert that features, training sets and every model's
  forecast come out identical (`tests/test_features.py`,
  `tests/test_models.py`). The conformal code has a similar test.
- LightGBM settings and the YoY window were picked on a validation window
  (origins Jun-Nov 2011) before running the test. One caveat: with 8-week
  horizons, a few validation targets reach into December 2011, so there is
  a small overlap with the first test weeks.

## Limitations

- 143 weeks is short. There are only two Christmases before the test
  window, and the December results rest on four weeks.
- 40 origins gives the Diebold-Mariano tests limited power, and I ran one
  test per model per horizon without a multiple-testing correction.
- Errors at the same origin are correlated across stores (a national
  shock hits everyone), so the conformal coverage guarantee is only
  approximate here.
- Store-level totals hide department-level patterns. The department-level
  version of this data (the original Kaggle competition) would be a better
  test of global models.

## License

MIT, see [LICENSE](LICENSE). Dataset terms are on its Kaggle page, linked in
[data/README.md](data/README.md).
