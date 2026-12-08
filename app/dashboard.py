"""Small Streamlit front end.

    streamlit run app/dashboard.py

Tab 1 forecasts the next 8 weeks past the end of the data for one store.
Tab 2 shows the backtest results from results/ (run scripts/run_experiments.py
first; the repo ships with a copy).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salespred import Panel, load_walmart  # noqa: E402
from salespred.conformal import conformal_quantile  # noqa: E402
from salespred.models import Combination, GlobalLGBM, SeasonalNaiveYoY  # noqa: E402

RES = ROOT / "results"
st.set_page_config(page_title="Sales Predictor", layout="wide")


@st.cache_resource
def get_panel():
    return Panel(load_walmart())


@st.cache_data
def backtest():
    path = RES / "backtest.csv.gz"
    return pd.read_csv(path, parse_dates=["target_date"]) if path.exists() else None


@st.cache_data
def future_forecast(model_key, horizon):
    panel = get_panel()
    models = {
        "Seasonal naive + YoY": SeasonalNaiveYoY(),
        "LightGBM residual": GlobalLGBM(residual=True),
        "Combination": Combination([SeasonalNaiveYoY(), GlobalLGBM(residual=True)], name="combo"),
    }
    m = models[model_key]
    t = panel.n_weeks - 1
    return np.vstack([m.forecast(panel, t, h) for h in range(1, horizon + 1)]), m.name


def interval_width(bt, model_name, h, alpha):
    """Conformal quantile from all backtest errors at this horizon."""
    if bt is None:
        return None
    g = bt[(bt.model == model_name) & (bt.h == h)]
    if g.empty:
        return None
    return conformal_quantile(np.abs(np.log(g.y / g.yhat)), alpha)


panel = get_panel()
bt = backtest()
st.title("Weekly sales forecasts, 45 Walmart stores")
tab1, tab2 = st.tabs(["Forecast", "Backtest results"])

with tab1:
    c1, c2, c3 = st.columns(3)
    store = c1.selectbox("Store", list(panel.stores), index=19)
    model_key = c2.selectbox("Model", ["Combination", "LightGBM residual", "Seasonal naive + YoY"])
    level = c3.select_slider("Interval", options=[0.8, 0.95], value=0.8)
    H = 8

    with st.spinner("fitting..."):
        fc, name = future_forecast(model_key, H)
    s = list(panel.stores).index(store)
    future = pd.date_range(panel.dates[-1] + pd.Timedelta(weeks=1), periods=H, freq="7D")
    yhat = fc[:, s]

    fig = go.Figure()
    fig.add_scatter(x=panel.dates, y=panel.sales[:, s], name="actual", line=dict(color="#37474f"))
    qs = [interval_width(bt, name, h, 1 - level) for h in range(1, H + 1)]
    if all(q is not None for q in qs):
        qs = np.array(qs)
        fig.add_scatter(x=list(future) + list(future[::-1]),
                        y=list(yhat * np.exp(qs)) + list((yhat * np.exp(-qs))[::-1]),
                        fill="toself", fillcolor="rgba(198,40,40,0.15)", line=dict(width=0),
                        name=f"{level:.0%} interval")
    fig.add_scatter(x=future, y=yhat, name="forecast", line=dict(color="#c62828"))
    fig.update_layout(height=420, margin=dict(t=20, b=20), yaxis_title="weekly sales ($)")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(pd.DataFrame({"week ending": future.date, "forecast": yhat.round(0)}),
                 hide_index=True)
    if bt is None:
        st.info("No backtest results found, so no intervals. Run scripts/run_experiments.py.")

with tab2:
    if bt is None:
        st.warning("results/backtest.csv.gz not found. Run scripts/run_experiments.py first.")
    else:
        summary = pd.read_csv(RES / "summary.csv", index_col=0)
        st.subheader("Overall test error (origins Dec 2011 to Aug 2012, horizons 1-8)")
        st.dataframe(summary.style.format({"WAPE": "{:.2%}", "sMAPE": "{:.2%}", "MASE": "{:.3f}"}))
        by_h = pd.read_csv(RES / "by_horizon.csv", index_col=0)
        fig = go.Figure()
        for m in by_h.index:
            fig.add_scatter(x=by_h.columns.astype(int), y=by_h.loc[m] * 100, name=m, mode="lines+markers")
        fig.update_layout(height=380, xaxis_title="horizon (weeks)", yaxis_title="WAPE (%)",
                          margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")

        st.subheader("Worst stores for the combination model")
        g = bt[bt.model == "combo"]
        per_store = g.groupby("store").apply(lambda x: (x.y - x.yhat).abs().sum() / x.y.sum(),
                                             include_groups=False)
        st.bar_chart(per_store.sort_values(ascending=False).head(15))
