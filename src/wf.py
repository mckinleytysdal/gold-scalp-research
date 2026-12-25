"""Parameter-grid evaluation and walk-forward validation helpers.

Protocol (fixed before looking at results):
  * Development data: 2022-01-01 .. 2025-12-31.
      walk-forward folds: train 2022-2023 -> test 2024; train 2022-2024 -> test 2025.
      Parameters are chosen ONLY on the train years of each fold.
  * Final holdout: 2026-01-01 .. 2026-11-30. Touched once, for the frozen finalists.
  * Selection score on train: t-statistic of per-trade P&L under BASE costs,
    requiring >= MIN_TRADES trades in the train period.
"""
import numpy as np
import pandas as pd

from engine import stats

FOLDS = [("2022-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
         ("2022-01-01", "2024-12-31", "2025-01-01", "2025-12-31")]
HOLDOUT = ("2026-01-01", "2026-11-30")
MIN_TRADES = 20


def tstat(p):
    p = np.asarray(p, float)
    if len(p) < 2:
        return np.nan
    sd = p.std(ddof=1)
    return p.mean() / (sd / np.sqrt(len(p))) if sd > 0 else np.nan


def score_table(df, keys, lo, hi):
    """Aggregate per parameter combo over dates [lo, hi]."""
    d = df[(df.date >= lo) & (df.date <= hi)]
    g = d.groupby(keys, observed=True)["pnl"]
    tab = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(ddof=1),
                        "win": g.apply(lambda s: (s > 0).mean())})
    tab["t"] = tab["mean"] / (tab["sd"] / np.sqrt(tab["n"]))
    return tab.reset_index()


def walk_forward(df, keys, min_trades=MIN_TRADES, top=1):
    """Pick best combo by train t-stat in each fold; return OOS trades + choices."""
    oos, picks = [], []
    for tr0, tr1, te0, te1 in FOLDS:
        tab = score_table(df, keys, tr0, tr1)
        tab = tab[tab.n >= min_trades].sort_values("t", ascending=False)
        if tab.empty:
            continue
        best = tab.iloc[0]
        sel = df.copy()
        for k in keys:
            sel = sel[sel[k] == best[k]]
        test = sel[(sel.date >= te0) & (sel.date <= te1)]
        te_tab = test["pnl"]
        picks.append({"fold_test": te0[:4], **{k: best[k] for k in keys}, "train_n": int(best.n),
                      "train_mean": best["mean"], "train_t": best.t,
                      "test_n": len(te_tab), "test_mean": te_tab.mean() if len(te_tab) else np.nan,
                      "test_t": tstat(te_tab)})
        oos.append(test.assign(fold=te0[:4]))
    oos = pd.concat(oos) if oos else pd.DataFrame()
    return oos, pd.DataFrame(picks)


def summarize(pnl_df, years=None):
    return stats(pnl_df["pnl"].values, years=years)
