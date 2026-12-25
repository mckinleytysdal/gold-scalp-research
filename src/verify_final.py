"""Independent re-computation of the frozen rule, to cross-check final_tests.py.

Usage: python src/verify_final.py TRADES.csv EVENTS.csv FROM TO

Shares only the tick loader and calendar with the main code. Signals, fills and
costs are re-implemented here from docs/PREREGISTRATION.md, without engine.py.
"""
import sys

import numpy as np
import pandas as pd

from data import load_day

LATENCY, HALF_SPREAD, SLIP, COMM = 300, 0.05, 0.20, 0.20


def one_release(utc):
    d = load_day(utc.date())
    if d is None:
        return None
    t, mid = d["t"], (d["bid"] + d["ask"]) / 2
    t0 = int(utc.timestamp() * 1000)

    def asof(x):
        return mid[np.searchsorted(t, x, side="right") - 1]

    before = asof(t0 - 1000)
    side = np.sign(asof(t0 + 3000) - before)
    # the day open is the last quote of the first UTC second that has a quote (as in sec_grid)
    first_second = t[0] // 1000
    day_open = mid[np.searchsorted(t, (first_second + 1) * 1000) - 1]
    drifts = [before - asof(t0 - 15 * 60_000), before - asof(t0 - 60 * 60_000), before - day_open]
    if side == 0 or any(np.sign(x) != side for x in drifts):
        return None
    i = np.searchsorted(t, t0 + 3000 + LATENCY)
    j = np.searchsorted(t, t[i] + 60_000 + LATENCY)
    return side * (mid[j] - mid[i]) - 2 * (HALF_SPREAD + SLIP) - COMM


def main():
    trades, events, lo, hi = sys.argv[1:5]
    ev = pd.read_csv(events, parse_dates=["utc"])
    ev = ev[ev.kind.isin(["CPI", "NFP"]) & (ev.utc >= lo) & (ev.utc < hi)]
    mine = {}
    for u in sorted(set(ev.utc)):
        p = one_release(u.tz_localize("UTC"))
        if p is not None:
            mine[f"{u:%Y-%m-%d}"] = p
    ref = pd.read_csv(trades).set_index("date").pnl.to_dict()
    gap = max((abs(mine[k] - ref[k]) for k in mine.keys() & ref.keys()), default=0.0)
    print(f"independent {len(mine)} trades, main {len(ref)} trades, "
          f"dates differ: {sorted(mine.keys() ^ ref.keys())}, largest P&L gap {gap:.2e}")
    sys.exit(0 if mine.keys() == ref.keys() and gap < 1e-6 else 1)


if __name__ == "__main__":
    main()
