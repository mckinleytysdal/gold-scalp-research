"""Reality check for the trend-alignment filter (development data 2022-2025 only).

Family searched: event set x alignment filter (6) x entry delay W (5) x hold H (7),
k=0, no stop/target. Statistic: the maximum t-stat of mean P&L over the whole family.
Null hypothesis: the pre-release drift signs carry no information about the
post-release move. Simulated by shuffling each event's triplet of pre-release drift
signs (15 min, 60 min, day) across events, which keeps the release moves, the costs
and the correlation between the three drift signs intact.
Usage: python src/permtest.py [cost=futures_mgc] [n_perm=2000]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
cost = sys.argv[1] if len(sys.argv) > 1 else "futures_mgc"
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
EVSETS = ["CPI+NFP", "CPI", "NFP", "CPI+NFP+FOMC", "all"]

from studio_batch import batch

with batch("gold-load"):
    df = pd.read_parquet(ROOT / "results" / f"grid_AT_{cost}.parquet")
df = df[(df.k == 0) & (df.sl == 0) & (df.tp == 0) & (df["align"] == "none") & df.evset.isin(EVSETS)]
# pre-release drift signs per event (independent of trade direction)
df = df.assign(s15=df.a15 * df.dir, s60=df.a60 * df.dir, sday=df.aday * df.dir)
events = df.drop_duplicates("T0")[["T0", "s15", "s60", "sday"]].reset_index(drop=True)
idx = {t: i for i, t in enumerate(events.T0)}
ev_i = df.T0.map(idx).values
dirs = df.dir.values
pnl = df.pnl.values
combo = df.groupby(["evset", "w", "H"], sort=False).ngroup().values
ncombo = combo.max() + 1
S = events[["s15", "s60", "sday"]].values


def max_t(Sx):
    s = Sx[ev_i]  # per-row drift signs
    a15, a60, ad = s[:, 0] * dirs, s[:, 1] * dirs, s[:, 2] * dirs
    masks = [np.ones(len(pnl), bool), a15 > 0, a60 > 0, ad > 0, (a15 > 0) & (a60 > 0),
             (a15 > 0) & (a60 > 0) & (ad > 0)]
    best = -np.inf
    for m in masks:
        n = np.bincount(combo[m], minlength=ncombo)
        s1 = np.bincount(combo[m], weights=pnl[m], minlength=ncombo)
        s2 = np.bincount(combo[m], weights=pnl[m] ** 2, minlength=ncombo)
        ok = n >= 10
        mean = s1[ok] / n[ok]
        var = (s2[ok] - n[ok] * mean ** 2) / (n[ok] - 1)
        t = mean / np.sqrt(var / n[ok])
        if len(t):
            best = max(best, np.nanmax(t))
    return best


with batch("gold-permutation") as job:
    rng = np.random.default_rng(12345)
    obs = max_t(S)
    samples = []
    for _ in range(NPERM):
        job.check()
        samples.append(max_t(S[rng.permutation(len(S))]))
    null = np.array(samples)
p = (1 + np.sum(null >= obs)) / (1 + NPERM)
print(f"cost={cost}: family size {ncombo * 6} cells, observed max t = {obs:.2f}")
print(f"null max t: median {np.median(null):.2f}, 95% {np.quantile(null, .95):.2f}, 99% {np.quantile(null, .99):.2f}")
print(f"permutation p-value (family-wise) = {p:.4f}  [{NPERM} permutations]")
(ROOT / "results" / f"permutation_{cost}.json").write_text(json.dumps({
    "family_cells": int(ncombo * 6), "permutations": NPERM, "observed_max_t": float(obs),
    "null_max_t_median": float(np.median(null)), "null_max_t_95": float(np.quantile(null, .95)),
    "p_family_wise": float(p)}, indent=1))
