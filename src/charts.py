"""Report charts (PNG) in report/img. Palette: validated default categorical slots
(blue #257de0, orange #f47230, aqua #00b894), text #191919/#666666, grid #e7e7e7."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
IMG = ROOT / "report" / "img"
IMG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 11, "figure.dpi": 130, "legend.frameon": False, "legend.labelcolor": INK2,
})


def load_trades(tag, cost):
    suffix = "" if cost == "futures_mgc" else f"_{cost}"
    f = RES / f"candidate_trades_{tag}_W3_H60{suffix}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["dt"] = pd.to_datetime(d["date"])
    return d.sort_values("dt")


def equity_chart():
    periods = [("presample", "Pre-sample 2015-2021 (untouched)"), ("dev", "Development 2022-2025 (rule found here)"),
               ("holdout", "Holdout 2026 (untouched)")]
    costs = [("futures_mgc", "Futures-style costs (MGC: 1-tick book, 2 ticks slip/side, $2 RT)", BLUE),
             ("base", "Spot/CFD costs (Dukascopy quoted spread + $0.20 slip/side + $0.20 RT)", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False,
                             gridspec_kw={"width_ratios": [7, 4, 1.6]})
    for ax, (tag, title) in zip(axes, periods):
        any_ = False
        for cost, lab, col in costs:
            d = load_trades(tag, cost)
            if d is None or d.empty:
                continue
            any_ = True
            eq = np.concatenate([[0], d.pnl.cumsum().values])
            x = np.concatenate([[d.dt.iloc[0] - pd.Timedelta(days=20)], d.dt.values])
            ax.step(x, eq, where="post", color=col, lw=2, label=lab)
            ax.plot(d.dt, d.pnl.cumsum(), "o", ms=4, color=col, mec="white", mew=1)
            ax.annotate(f"{eq[-1]:+.1f}", (x[-1], eq[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")
        ax.axhline(0, color=AXIS, lw=0.8)
        n = len(load_trades(tag, "futures_mgc")) if load_trades(tag, "futures_mgc") is not None else 0
        ax.set_title(f"{title}\n{n} trades", fontsize=10)
        if not any_:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=INK2)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    axes[0].set_ylabel("cumulative P&L, USD per oz (x10 = USD per MGC contract)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5)
    fig.suptitle("Candidate AT-CPI/NFP: equity curves, 1 oz per trade", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(IMG / "equity_candidate.png")
    plt.close(fig)


def burst_chart():
    f = RES / "bursts.parquet"
    if not f.exists():
        return
    df = pd.read_parquet(f)
    g = df[df.N == 10].groupby("k").agg(f60=("f60", "mean"), c60=("c60", "mean"), n=("z", "size"))
    ev = df[(df.N == 10) & (df.ev == 1)].groupby("k").agg(f60=("f60", "mean"))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.f60, 0.38, color=BLUE, label="all bursts, all hours: mid move next 60 s")
    ax.bar(x + 0.2, ev.reindex(g.index).f60, 0.38, color=AQUA, label="bursts within 10 min of a major release")
    ax.plot(x, g.c60, "_", ms=28, mew=2, color=ORANGE, label="round-trip quoted spread (cost floor)")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(x, [f"k={k}\n(n={n:,})" for k, n in zip(g.index, g.n)])
    ax.set_xlabel("burst size: 10-second move >= k x local sigma")
    ax.set_ylabel("USD per oz")
    ax.set_title("Continuation after 10-second bursts, 2022-2025, before costs", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "bursts_continuation.png")
    plt.close(fig)


def census_chart(rows):
    """rows: list of (label, pct_positive_train, pct_positive_test)"""
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    y = np.arange(len(rows))
    ax.barh(y + 0.2, [r[1] for r in rows], 0.38, color=BLUE, label="2022-2023 (train)")
    ax.barh(y - 0.2, [r[2] for r in rows], 0.38, color=ORANGE, label="2024-2025 (test)")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("% of parameter combinations with positive mean P&L after costs")
    for yy, r in zip(y, rows):
        ax.text(max(r[1], r[2]) + 0.5, yy, f"{r[1]:.1f}% / {r[2]:.1f}%", va="center", fontsize=8, color=INK)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("How much of each rule family is profitable at all?", loc="left")
    fig.tight_layout()
    fig.savefig(IMG / "census.png")
    plt.close(fig)


def cost_heatmap(tag="dev"):
    from candidate import candidate_trades  # noqa
    return


if __name__ == "__main__":
    equity_chart()
    burst_chart()
    import json
    cf = RES / "census.json"
    if cf.exists():
        census_chart(json.loads(cf.read_text()))
    print("charts in", IMG)
