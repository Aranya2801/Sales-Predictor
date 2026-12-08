"""Plots for the report. Reads results/ (run run_experiments.py first)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salespred import Panel, load_walmart  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

MAIN = {
    "snaive": ("seasonal naive", "#9e9e9e", "--"),
    "snaive_yoy": ("seasonal naive + YoY", "#5c6bc0", "-"),
    "ridge_global_exog": ("ridge (global, exog)", "#26a69a", "-"),
    "lgbm_global": ("LightGBM (global)", "#ffa726", "--"),
    "lgbm_global_resid": ("LightGBM residual", "#ef6c00", "-"),
    "combo": ("combination", "#c62828", "-"),
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def total_sales(panel):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    total = panel.sales.sum(axis=1) / 1e6
    ax.plot(panel.dates, total, color="#37474f", lw=1.2)
    ax.axvspan(panel.dates[96], panel.dates[-1], color="#ef6c00", alpha=0.08, label="test targets")
    ax.axvspan(panel.dates[73], panel.dates[95], color="#5c6bc0", alpha=0.08, label="validation targets")
    for d in panel.dates[panel.holiday[:, 0] == 1]:
        ax.axvline(d, color="#c62828", lw=0.6, alpha=0.4)
    ax.set_ylabel("total weekly sales ($M)")
    ax.set_title("All 45 stores combined (red lines = weeks with Holiday_Flag = 1)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "total_sales.png")


def by_horizon():
    df = pd.read_csv(RES / "by_horizon.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m, (label, c, ls) in MAIN.items():
        ax.plot(df.columns.astype(int), df.loc[m] * 100, label=label, color=c, ls=ls, marker="o", ms=3)
    ax.set_xlabel("horizon (weeks ahead)")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Test error by forecast horizon")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "wape_by_horizon.png")


def december(panel):
    r = pd.read_csv(RES / "backtest.csv.gz", parse_dates=["target_date"])
    r = r[r.target_date.dt.month == 12]
    w = r.groupby(["model", "target_date"]).apply(
        lambda g: (g.y - g.yhat).abs().sum() / g.y.sum(), include_groups=False).unstack()
    models = ["snaive_yoy", "lgbm_global", "lgbm_global_resid", "ridge_global_exog"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.2
    x = range(w.shape[1])
    for i, m in enumerate(models):
        label, c, _ = MAIN[m]
        ax.bar([j + (i - 1.5) * width for j in x], w.loc[m] * 100, width, label=label, color=c)
    ax.set_xticks(list(x), [d.strftime("%d %b %Y") for d in w.columns])
    ax.set_ylabel("WAPE (%)")
    ax.set_title("December 2011 target weeks, all horizons pooled")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "december_errors.png")


def intervals(panel, store=20, h=4):
    iv = pd.read_csv(RES / "intervals_combo.csv.gz", parse_dates=["target_date"])
    g = iv[(iv.store == store) & (iv.h == h)].dropna(subset=["lo_0.05"]).sort_values("target_date")
    s = list(panel.stores).index(store)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(panel.dates[60:], panel.sales[60:, s] / 1e6, color="#37474f", lw=1, label="actual")
    ax.fill_between(g.target_date, g["lo_0.05"] / 1e6, g["hi_0.05"] / 1e6, color="#c62828", alpha=0.12, label="95% interval")
    ax.fill_between(g.target_date, g["lo_0.2"] / 1e6, g["hi_0.2"] / 1e6, color="#c62828", alpha=0.25, label="80% interval")
    ax.plot(g.target_date, g.yhat / 1e6, color="#c62828", lw=1.2, label=f"forecast ({h} weeks ahead)")
    ax.set_ylabel("weekly sales ($M)")
    ax.set_title(f"Store {store}: combination forecast with walk-forward conformal intervals")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    save(fig, f"intervals_store{store}.png")


def coverage():
    c = pd.read_csv(RES / "conformal.csv")
    c = c[c.model == "combo"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for nominal, color in [(0.8, "#5c6bc0"), (0.95, "#c62828")]:
        d = c[c.nominal == nominal]
        ax.plot(d.h, d.coverage * 100, marker="o", color=color, label=f"{nominal:.0%} target")
        ax.axhline(nominal * 100, color=color, ls=":", lw=1)
    ax.set_xlabel("horizon (weeks ahead)")
    ax.set_ylabel("empirical coverage (%)")
    ax.set_ylim(70, 100)
    ax.set_title("Interval coverage on the test window")
    ax.legend(frameon=False)
    save(fig, "coverage.png")


def importance():
    imp = pd.read_csv(RES / "feature_importance.csv", index_col=0)
    top = imp["h1"].sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(top.index, top.values * 100, color="#ef6c00")
    ax.set_xlabel("share of total gain (%)")
    ax.set_title("LightGBM residual model, h = 1")
    save(fig, "feature_importance.png")


if __name__ == "__main__":
    panel = Panel(load_walmart())
    total_sales(panel)
    by_horizon()
    december(panel)
    intervals(panel)
    coverage()
    importance()
