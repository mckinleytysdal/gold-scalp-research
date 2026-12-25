"""Sanity tests for the execution simulator (run: python tests/test_engine.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engine import exec_trade, first_impulse, mid_at, range_between  # noqa: E402

# quotes every 100 ms, spread 0.20, mid rises 0.01 per tick from 2000
t = np.arange(0, 200_000, 100, dtype=np.int64)
mid = 2000 + 0.01 * np.arange(len(t))
bid, ask = mid - 0.10, mid + 0.10


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, (a, b)


# 1) long, no costs except spread, 10 s hold, zero latency
pnl, e, x, te, tx, k = exec_trade(t, bid, ask, 1000, 1, 10_000, 0, 0, 0, 0.0, 0.0, 1.0, 0.0)
approx(e, mid[10] + 0.10)
approx(x, mid[110] - 0.10)
approx(pnl, 1.0 - 0.20)
assert k == 0 and te == 1000 and tx == 11000

# 2) latency 300 ms delays both fills by 3 ticks
pnl, e, x, te, tx, k = exec_trade(t, bid, ask, 1000, 1, 10_000, 0, 0, 300, 0.0, 0.0, 1.0, 0.0)
assert te == 1300 and tx == 11600, (te, tx)

# 3) slippage and commission are charged
pnl2, *_ = exec_trade(t, bid, ask, 1000, 1, 10_000, 0, 0, 0, 0.2, 0.3, 1.0, 0.0)
approx(pnl2, 1.0 - 0.20 - 0.40 - 0.30)

# 4) short in a rising market loses; stop fires
pnl, e, x, te, tx, k = exec_trade(t, bid, ask, 1000, -1, 60_000, 0.5, 0, 0, 0.0, 0.0, 1.0, 0.0)
assert k == 1 and pnl <= -0.5 + 1e-9, (k, pnl)

# 5) take-profit fills at the limit price
pnl, e, x, te, tx, k = exec_trade(t, bid, ask, 1000, 1, 60_000, 0, 0.5, 0, 0.0, 0.0, 1.0, 0.0)
assert k == 2
approx(pnl, 0.5)

# 6) helpers
approx(mid_at(t, bid, ask, 1050), mid[10])
hi, lo = range_between(t, bid, ask, 1000, 2000)
approx(hi, mid[19]); approx(lo, mid[10])
tt, d, mv = first_impulse(t, bid, ask, 0, 200_000, 5_000, 0.5)
assert d == 1 and tt == 5000, (tt, d)

print("all engine tests passed")

