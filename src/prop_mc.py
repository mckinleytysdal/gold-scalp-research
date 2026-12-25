"""Monte Carlo of a prop-firm evaluation using a strategy's per-trade P&L distribution.

Bootstraps trades (USD/oz) from the given CSVs, sizes them in MGC contracts (10 oz),
and simulates an evaluation: profit target, trailing max loss (end-of-trade
approximation of an end-of-day trailing drawdown), a consistency rule (best day must
be < X% of total profit) and a monthly fee while the evaluation is open.

Usage: python src/prop_mc.py trades1.csv [trades2.csv ...] [--per_year=5] [--contracts=3]
       [--target=3000] [--maxloss=2000] [--consistency=0.5] [--fee=49] [--months=36]
The defaults mirror a $50K futures evaluation; they are placeholders: check the firm's
current terms. Rule-compliance notes are in the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARG = {a.split("=")[0][2:]: float(a.split("=")[1]) for a in sys.argv if a.startswith("--")}
files = [a for a in sys.argv[1:] if not a.startswith("--")]
PER_YEAR = ARG.get("per_year", 5.0)
CONTRACTS = int(ARG.get("contracts", 3))
TARGET = ARG.get("target", 3000.0)
MAXLOSS = ARG.get("maxloss", 2000.0)
CONS = ARG.get("consistency", 0.5)
FEE = ARG.get("fee", 49.0)
MONTHS = int(ARG.get("months", 36))
NSIM = 20000

pnl = np.concatenate([pd.read_csv(f).pnl.values for f in files])
OZ = ARG.get("oz", 10.0 * CONTRACTS)       # position size in troy ounces (overrides contracts)
STATIC = "static" in ARG                    # --static=1: max loss measured from the start balance
DAILY = ARG.get("daily", 1e18)              # daily loss limit (one trade per release day)
usd = pnl * OZ
rng = np.random.default_rng(7)
lam = PER_YEAR / 12.0
passed = failed = 0
months_used, fees = [], []
for _ in range(NSIM):
    eq = peak = 0.0
    best = 0.0
    done = None
    for m in range(1, MONTHS + 1):
        for _ in range(rng.poisson(lam)):
            x = rng.choice(usd)
            eq += x
            best = max(best, x)
            peak = 0.0 if STATIC else max(peak, eq)
            if peak - eq >= MAXLOSS or -x >= DAILY:
                done = ("fail", m)
                break
            if eq >= TARGET and best < CONS * eq:
                done = ("pass", m)
                break
        if done:
            break
    m = done[1] if done else MONTHS
    months_used.append(m)
    fees.append(m * FEE)
    if done and done[0] == "pass":
        passed += 1
    elif done:
        failed += 1
print(f"trade pool n={len(pnl)}, mean {pnl.mean():.2f} $/oz, sd {pnl.std():.2f}; "
      f"{OZ:g} oz -> mean ${usd.mean():.0f}/trade, worst ${usd.min():.0f}")
print(f"{PER_YEAR:g} trades/yr, target ${TARGET:,.0f}, trailing max loss ${MAXLOSS:,.0f}, "
      f"consistency {CONS:.0%}, fee ${FEE:.0f}/month, daily limit {DAILY:,.0f}, static={STATIC}, horizon {MONTHS} months")
print(f"P(pass) {passed/NSIM:.1%}  P(fail) {failed/NSIM:.1%}  P(still open at horizon) {1-(passed+failed)/NSIM:.1%}")
print(f"median months used {np.median(months_used):.0f}, mean fees paid ${np.mean(fees):,.0f}")
