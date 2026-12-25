"""How much of the development result could the size of the search explain?

Uses 2022-2025 data only. Run after the final tests, as a diagnosis: it did not
influence the pre-registered verdict.

Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014): the probability that the
true per-trade Sharpe ratio exceeds the best value expected from N skill-less
trials. The trials here overlap heavily, so the effective N is unknown and well
below the raw count. The result is therefore reported for a range of N.

Usage: python src/selection_check.py   (writes results/selection_check.json)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEYS = {"A": ["evset", "w", "k", "H", "sl", "tp"],
        "B": ["evset", "R", "b", "wait", "H", "sl", "tp"],
        "C": ["evset", "a", "b", "N", "k", "H", "sl", "tp"],
        "AT": ["evset", "align", "w", "k", "H", "sl", "tp"],
        "ATL": ["evset", "align", "w", "k", "H", "sl", "tp"]}
MIN_TRADES = 20
BINS = np.arange(-15, 12.01, 0.5)


def expected_max_sharpe(sr_sd, n_trials):
    g = np.euler_gamma
    return sr_sd * ((1 - g) * st.norm.ppf(1 - 1 / n_trials) + g * st.norm.ppf(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(pnl, sr_sd, n_trials):
    x = np.asarray(pnl, float)
    sr = x.mean() / x.std(ddof=1)
    skew, kurt = st.skew(x), st.kurtosis(x, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(st.norm.cdf((sr - expected_max_sharpe(sr_sd, n_trials)) * np.sqrt(len(x) - 1) / denom))


def main():
    cand = pd.read_csv(RES / "candidate_trades_dev_W3_H60.csv").pnl.values
    tabs, total = [], 0
    for rule, keys in KEYS.items():
        df = pd.read_parquet(RES / f"grid_{rule}_futures_mgc.parquet", columns=keys + ["pnl"])
        g = df.groupby(keys, observed=True).pnl.agg(["size", "mean", "std"]).reset_index()
        total += len(g)
        g = g[(g["size"] >= MIN_TRADES) & (g["std"] > 0)]
        g["sr"] = g["mean"] / g["std"]
        g["t"] = g.sr * np.sqrt(g["size"])
        tabs.append(g.assign(rule=rule))
        print(rule, len(g), "best:", g.sort_values("t").iloc[-1].to_dict())
    allc = pd.concat(tabs)
    sr_sd = float(allc.sr.std(ddof=1))
    at = pd.read_parquet(RES / "grid_AT_futures_mgc.parquet")
    at = at[(at.evset == "CPI+NFP") & (at["align"] == "all3") & (at.k == 0) & (at.sl == 0) & (at.tp == 0) & (at.H == 60)]
    near = at.groupby("w").pnl.agg(["size", "mean", "std"])
    clipped = np.clip(allc.t, BINS[0], BINS[-1])
    out = {"parameter_sets": total, "with_20_trades": len(allc), "sharpe_sd_across_sets": sr_sd,
           "share_positive": float((allc["mean"] > 0).mean()), "share_t_above_candidate": float((allc.t >= 3.696).mean()),
           "candidate_sharpe_per_trade": float(cand.mean() / cand.std(ddof=1)),
           "deflated_sharpe": {str(n): deflated_sharpe(cand, sr_sd, n) for n in (10, 100, 1000, 10_000, total)},
           "expected_max_sharpe": {str(n): float(expected_max_sharpe(sr_sd, n)) for n in (10, 100, 1000, 10_000, total)},
           "neighbours_by_signal_seconds": {str(w): {"n": int(r["size"]), "mean": float(r["mean"]),
                                                     "t": float(r["mean"] / r["std"] * np.sqrt(r["size"]))}
                                            for w, r in near.iterrows()},
           "t_hist": {"edges": BINS.tolist(), "counts": np.histogram(clipped, BINS)[0].tolist()}}
    (RES / "selection_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "t_hist"}, indent=1))


if __name__ == "__main__":
    main()
