"""Conditional continuation of bursts: trend alignment, tick-rate spike, day type."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "results" / "bursts.parquet")
day = pd.read_csv(ROOT / "results" / "day_features.csv")
df = df.merge(day[["date", "asia_x", "prev_x", "gap"]], on="date", how="left")
pd.set_option("display.width", 250)


def tab(d, by, H=(30, 60, 120)):
    agg = {"n": ("z", "size")}
    for h in H:
        agg[f"f{h}"] = (f"f{h}", "mean")
    agg["c60"] = ("c60", "mean")
    g = d.groupby(by, observed=True).agg(**agg)
    for h in H:
        g[f"t{h}"] = d.groupby(by, observed=True)[f"f{h}"].apply(lambda s: s.mean() / (s.std() / np.sqrt(len(s))))
    return g.round(3)


base = df[(df.N == 10) & (df.k >= 4)]
print("N=10 k>=4 by 1h-trend alignment (+1 = burst in direction of prior hour)\n", tab(base, "al1h"))
print("\nby 15m alignment\n", tab(base, "al15"))
print("\nby day alignment\n", tab(base, "alday"))
base = base.assign(tickq=pd.qcut(base.tickx, 5))
print("\nby tick-rate spike quintile\n", tab(base, "tickq"))
print("\nby asia range expansion\n", tab(base.assign(ax=pd.cut(base.asia_x, [0, .8, 1.2, 1.6, 2.5, 99])), "ax"))
print("\nby prev-day range expansion\n", tab(base.assign(px=pd.cut(base.prev_x, [0, .8, 1.2, 1.6, 2.5, 99])), "px"))
print("\nall-three-aligned, events vs not\n", tab(base[(base.al1h > 0) & (base.al15 > 0) & (base.alday > 0)], "ev"))
print("\nnear events, by k and N\n", tab(df[df.ev == 1], ["N", "k"]))
print("\nby year (N=10,k>=4)\n", tab(base.assign(y=base.date.str[:4]), "y"))
