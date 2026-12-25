"""Evaluate one fixed rule ("candidate") across cost scenarios, years, and a cost grid.

Candidate AT-CPI/NFP (frozen 2026-12-08 before any 2026 data was evaluated):
  events  : US CPI and Employment Situation (NFP) releases, 08:30 New York time
  signal  : m = mid(T0 + W s) - mid(T0 - 1 s)
  filter  : sign(m) must equal sign(mid(T0-1s) - mid(T0-15min)),
            sign(mid(T0-1s) - mid(T0-60min)) and sign(mid(T0-1s) - UTC-day open)
  entry   : market order in direction of m, decided at T0 + W s (fills after latency)
  exit    : time stop H s after the entry fill; no stop-loss, no target
Usage: python src/candidate.py [--holdout] [--W=3] [--H=60]
"""
import sys
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from engine import COST_SCENARIOS, Costs, stats
from rules import run, signal_A
from windows import event_windows
from grid_events import attach_refs

ROOT = Path(__file__).resolve().parents[1]
ARG = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv if a.startswith("--") and "=" in a}
W = float(ARG.get("W", 3))
H = int(ARG.get("H", 60))
KINDS = ARG.get("kinds", "CPI,NFP").split(",")
ALIGN = ARG.get("align", "all3")


def candidate_trades(ws, costs, W=W, H=H, kinds=KINDS, align=ALIGN):
    sel = [w for w in ws if any(k in w["label"].split("+") for k in kinds)]
    tr = pd.DataFrame(run(sel, signal_A, (W, 0.0), H, 0, 0, costs))
    if tr.empty:
        return tr
    ref = {w["T0"]: w for w in sel}
    for col, key in [("a15", "p15"), ("a60", "p60"), ("aday", "pday")]:
        tr[col] = [np.sign(ref[t]["px"] - ref[t][key]) * d for t, d in zip(tr.T0, tr.dir)]
    if align == "all3":
        tr = tr[(tr.a15 > 0) & (tr.a60 > 0) & (tr.aday > 0)]
    elif align == "none":
        pass
    tr["year"] = tr.date.str[:4]
    return tr.reset_index(drop=True)


def fmt(d):
    return {k: (round(v, 3) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def presample_windows(rebuild=False):
    """CPI/NFP 2015-2021 (never used in development). Built from Dukascopy hours
    (2015-01..2021-05) and the HF mirror (2021-06..2021-12)."""
    import pickle
    import datetime as dt
    from windows import cut, CACHE
    from sec_grid import build
    f = CACHE / "presample.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    ev = pd.read_csv(ROOT / "calendar" / "presample_events.csv", parse_dates=["utc"]).rename(columns={"kind": "label"})
    for d in ev.utc.dt.date.unique():
        build(d, force=True)
    ws = attach_refs(cut(ev[["label", "utc"]]))
    f.write_bytes(pickle.dumps(ws))
    return ws


def main():
    holdout = "--holdout" in sys.argv
    presample = "--presample" in sys.argv
    if presample:
        ws = presample_windows(rebuild="--rebuild" in sys.argv)
        span, years = "PRE-SAMPLE 2015-2021 (untouched)", 7.0
    else:
        ws = attach_refs(event_windows(rebuild="--rebuild" in sys.argv))
        ws = [w for w in ws if (w["date"] >= "2026-01-01") == holdout]
        span = "HOLDOUT 2026-01..2026-11" if holdout else "DEVELOPMENT 2022-2025"
        years = (11 / 12) if holdout else 4.0
    print(f"Candidate AT {KINDS} align={ALIGN} W={W}s H={H}s | {span}")
    for name, c in COST_SCENARIOS.items():
        tr = candidate_trades(ws, c)
        print(f"{name:12s} {c.label():45s}", fmt(stats(tr.pnl.values, years=years)) if len(tr) else "no trades")
    tr = candidate_trades(ws, COST_SCENARIOS["futures_mgc"])
    if len(tr):
        print("\nper year (futures_mgc):")
        for y, g in tr.groupby("year"):
            print(" ", y, fmt(stats(g.pnl.values)))
        print("per event type (futures_mgc):")
        for y, g in tr.groupby("label"):
            print(" ", y, fmt(stats(g.pnl.values)))
    # cost grid: latency x slippage (futures-style fixed 1-tick book)
    print("\ncost grid, futures-style book $0.10, comm $0.20 RT: mean $/oz (n trades)")
    lats, slips = [200, 300, 500, 1000, 2000], [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    grid = pd.DataFrame(index=lats, columns=slips, dtype=float)
    for lat, sl in itertools.product(lats, slips):
        t2 = candidate_trades(ws, Costs(lat, sl, 0.20, 1.0, 0.10, 0.10))
        grid.loc[lat, sl] = t2.pnl.mean() if len(t2) else np.nan
    grid.index.name = "latency ms \\ slip $/side"
    print(grid.round(2).to_string())
    print("\nquoted Dukascopy spread x mult, lat 300, slip 0.20, comm 0.20:")
    for mult in [0.25, 0.5, 0.75, 1.0]:
        t2 = candidate_trades(ws, Costs(300, 0.20, 0.20, mult, 0.10))
        print(f"  spread x{mult}: mean {t2.pnl.mean():.2f} $/oz, n={len(t2)}")
    tag = "presample" if presample else ("holdout" if holdout else "dev")
    tr.to_csv(ROOT / "results" / f"candidate_trades_{tag}_W{W:g}_H{H}.csv", index=False)
    for cname in ["base", "stress", "zero"]:
        candidate_trades(ws, COST_SCENARIOS[cname]).to_csv(
            ROOT / "results" / f"candidate_trades_{tag}_W{W:g}_H{H}_{cname}.csv", index=False)


if __name__ == "__main__":
    main()
