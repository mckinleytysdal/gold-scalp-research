"""Charts for the README and the report (PNG files in report/img).

Every chart is drawn from saved files in results/. Nothing is recomputed on the
final test periods. Usage: python src/charts.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
IMG = ROOT / "report" / "img"
IMG.mkdir(parents=True, exist_ok=True)

# colour follows the period in every chart
DEV, FINAL, RECENT = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PERIODS = [("2015-2021", "2015-2021: final test", FINAL, "final_trades_2015-2021.csv"),
           ("dev", "2022-2025: rule was picked here", DEV, "candidate_trades_dev_W3_H60.csv"),
           ("2026", "2026: descriptive only", RECENT, "final_trades_2026.csv")]

plt.rcParams.update({
    "font.family": "Segoe UI" if any(f.name == "Segoe UI" for f in fontManager.ttflist) else "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "legend.frameon": False,
    "legend.labelcolor": INK2, "savefig.dpi": 200, "text.color": INK,
})


def read(name):
    return json.loads((RES / name).read_text())


def save(fig, name):
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)


def money(v):
    return f"{'+' if v > 0 else '−'}${abs(v):.2f}"


def verdict_chart():
    """Every trade, with the mean and 95% interval, before and after new data."""
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    rng = np.random.default_rng(3)
    rows = [("dev", "2022-2025\nrule picked here", DEV, read("dev_summary.json")),
            ("2015-2021", "2015-2021\nfinal test", FINAL, read("final_tests.json")["2015-2021"])]
    for y, (key, _, color, res) in zip([1, 0], rows):
        pnl = pd.read_csv(RES / next(p[3] for p in PERIODS if p[0] == key)).pnl
        s = res["primary_costs"]
        ax.scatter(pnl, y + rng.uniform(-0.13, 0.13, len(pnl)), s=34, color=color, alpha=0.75, edgecolor="white", lw=0.8)
        ax.plot(s["ci95"], [y + 0.31] * 2, color=INK, lw=2, solid_capstyle="round")
        ax.plot(s["mean"], y + 0.31, "o", ms=8, color=INK, mec="white", mew=1.5)
        ax.annotate(f"mean {money(s['mean'])}, {s['n']} trades", (s["ci95"][1], y + 0.31), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    ax.set_yticks([1, 0], [r[1] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-0.35, 1.6)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Net P&L per trade, USD per ounce. Dots are trades; bars are 95% intervals for the mean")
    ax.set_title("The rule made money where it was picked and lost money on new data")
    save(fig, "verdict.png")


def cumulative_chart():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True, gridspec_kw={"width_ratios": [42, 20, 9], "wspace": 0.08})
    for ax, (_, title, color, name) in zip(axes, PERIODS):
        d = pd.read_csv(RES / name).sort_values("date")
        eq = np.concatenate([[0], d.pnl.cumsum()])
        ax.plot(range(len(eq)), eq, color=color, lw=2, solid_joinstyle="round")
        ax.plot(len(d), eq[-1], "o", ms=8, color=color, mec="white", mew=1.5)
        ax.annotate(f"{'+' if eq[-1] > 0 else '−'}${abs(eq[-1]):.0f}", (len(d), eq[-1]), xytext=(0, 9 if eq[-1] > 0 else -17),
                    textcoords="offset points", ha="right" if len(d) > 5 else "center", fontsize=9.5)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(title.replace(": ", "\n"), fontsize=9.5)
        ax.set_xlim(-0.5, len(d) + (1.5 if len(d) > 5 else 0.7))
        ax.set_xticks([0, len(d)] if len(d) < 10 else range(0, len(d) + 1, 10))
    axes[0].set_ylim(-88, 88)
    axes[0].set_ylabel("Cumulative USD per ounce")
    fig.supxlabel("Trade number (each period starts from zero)", fontsize=10, color=INK2, y=-0.04)
    fig.suptitle("Steady losses in the final test, before a run that looked like skill", x=0.125, y=1.1, ha="left",
                 fontsize=11.5, fontweight="semibold")
    save(fig, "cumulative.png")


def cost_chart():
    labels = [("zero", "No costs"), ("futures_mgc", "Futures-style (primary)"), ("optimistic", "Optimistic spot"),
              ("base", "Spot"), ("stress", "Stress"), ("harsh", "Harsh")]
    dev, fin = read("dev_summary.json")["by_cost"], read("final_tests.json")["2015-2021"]["by_cost"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    y = np.arange(len(labels))[::-1]
    for off, res, color, lab in [(0.14, dev, DEV, "2022-2025: rule was picked here"),
                                 (-0.14, fin, FINAL, "2015-2021: final test")]:
        for yy, (k, _) in zip(y, labels):
            ax.plot(res[k]["ci95"], [yy + off] * 2, color=color, lw=2, solid_capstyle="round")
        ax.plot([res[k]["mean"] for k, _ in labels], y + off, "o", ms=8, color=color, mec="white", mew=1.5, label=lab)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [v for _, v in labels])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean P&L per trade, USD per ounce, with 95% interval")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.13), ncol=2, fontsize=9, handletextpad=0.2)
    ax.set_title("Cheaper execution would not have saved it", pad=24)
    save(fig, "costs.png")


def search_chart():
    r = read("selection_check.json")
    edges, counts = np.array(r["t_hist"]["edges"]), np.array(r["t_hist"]["counts"])
    t = read("dev_summary.json")["primary_costs"]["t"]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.bar(edges[:-1], counts, width=0.44, align="edge", color=DEV)
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(t, color=INK2, lw=1.5, dashes=(6, 4))
    ax.annotate(f"chosen rule, t = {t:.1f}", (t, counts.max() * 0.82), xytext=(7, 0), textcoords="offset points", fontsize=9.5)
    ax.annotate(f"{1 - r['share_positive']:.1%} of sets\nlost money", (-6.5, counts.max() * 0.72), ha="right", fontsize=9.5)
    ax.set_xticks([-15, -10, -5, 0, 5, 10], ["−15 or\nlower", "−10", "−5", "0", "5", "10"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("t-statistic of mean net P&L, 2022-2025, futures-style costs")
    ax.set_ylabel("Sets with 20+ trades")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"The chosen rule came from the far edge of {r['with_20_trades']:,} tested sets")
    save(fig, "search.png")


def burst_chart():
    f = RES / "bursts.parquet"
    if not f.exists():
        return
    df = pd.read_parquet(f, columns=["N", "k", "ev", "f60", "c60"])
    df = df[df.N == 10]
    g = df.groupby("k").agg(f60=("f60", "mean"), c60=("c60", "mean"), n=("f60", "size"))
    ev = df[df.ev == 1].groupby("k").f60.mean().reindex(g.index)
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = np.arange(len(g))
    ax.bar(x - 0.13, g.f60, 0.24, color=DEV, label="All bursts: move over the next 60 s")
    ax.bar(x + 0.13, ev, 0.24, color=RECENT, label="Within 10 min of a major release")
    ax.plot(x, g.c60, "_", ms=34, mew=2, color=FINAL, label="Quoted round-trip spread")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [f"{k:g}×\n{n:,} bursts" for k, n in zip(g.index, g.n)])
    ax.set_xlabel("Size of the 10-second burst, in multiples of local volatility")
    ax.set_ylabel("USD per ounce")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(-0.01, 1.13), ncol=3, columnspacing=1.2, handletextpad=0.6, markerscale=0.5)
    ax.set_title("Bursts do not continue far enough to pay the spread, 2022-2025", pad=24)
    save(fig, "bursts_continuation.png")


if __name__ == "__main__":
    for draw in (verdict_chart, cumulative_chart, cost_chart, search_chart, burst_chart):
        draw()
    print("charts in", IMG)
