"""Run the pre-registered final tests (docs/PREREGISTRATION.md).

Usage:
  python src/final_tests.py --dev     reproduce the known development result
  python src/final_tests.py --check   data coverage only; computes no P&L
  python src/final_tests.py --run     both final tests, once

--run refuses to start if the rules or code have uncommitted changes, if any
release lacks usable quotes, or if a result file already exists.
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

from candidate import ROOT, candidate_trades
from data import load_day
from engine import COST_SCENARIOS
from grid_events import attach_refs
from sec_grid import build
from windows import cut, event_windows

OUT = ROOT / "results" / "final_tests.json"
GOOD_FRIDAYS = {"2015-04-03", "2017-04-14", "2020-04-10", "2021-04-02", "2026-04-03"}
NO_SOURCE_DATA = {"2020-08-12"}  # source returns an empty file for the release hour; see Amendments
PRIMARY_COST = "futures_mgc"
MIN_TRADES = 20
ALPHA = 0.05


def load_events(period):
    name = "presample_events.csv" if period == "2015-2021" else "events.csv"
    ev = pd.read_csv(ROOT / "calendar" / name, parse_dates=["utc"])
    ev = ev[ev.kind.isin(["CPI", "NFP"])]
    lo, hi = ("2015-01-01", "2022-01-01") if period == "2015-2021" else ("2026-01-01", "2026-12-01")
    ev = ev[(ev.utc >= lo) & (ev.utc < hi)]
    ev = ev[~ev.utc.dt.strftime("%Y-%m-%d").isin(GOOD_FRIDAYS | NO_SOURCE_DATA)]
    return ev.groupby("utc", as_index=False).agg(label=("kind", lambda s: "+".join(sorted(set(s)))))


def load_windows(period):
    """Return (windows, problems). A problem is a release the rule cannot be evaluated on."""
    ev = load_events(period)
    problems = []
    for day in ev.utc.dt.date.unique():
        if load_day(day) is None or not build(day):
            problems.append(f"{day}: no usable quotes")
    ws = attach_refs(cut(ev[["label", "utc"]]))
    have = {w["T0"] for w in ws}
    for r in ev.itertuples():
        if int(r.utc.value // 10**6 if r.utc.unit == "ns" else r.utc.timestamp() * 1000) not in have:
            problems.append(f"{r.utc}: no window")
    for w in ws:
        bad = [k for k in ("atr", "px", "p15", "p60", "pday") if not np.isfinite(w[k])]
        near = int(np.sum((w["t"] >= w["T0"] - 60_000) & (w["t"] < w["T0"] + 90_000)))
        if bad or near < 20:
            problems.append(f"{w['date']}: missing {bad}, {near} quotes around the release")
    return ws, problems


def summarise(pnl):
    x = np.asarray(pnl, float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    se = x.std(ddof=1) / np.sqrt(n)
    half = st.t.ppf(0.975, n - 1) * se
    return {"n": n, "mean": float(x.mean()), "median": float(np.median(x)), "sd": float(x.std(ddof=1)),
            "t": float(x.mean() / se), "p_one_sided": float(st.t.sf(x.mean() / se, n - 1)),
            "ci95": [float(x.mean() - half), float(x.mean() + half)], "win_rate": float((x > 0).mean())}


def verdict(s):
    if s["n"] < MIN_TRADES:
        return "inconclusive"
    return "pass" if s["mean"] > 0 and s["p_one_sided"] < ALPHA else "fail"


def evaluate(ws):
    trades = {name: candidate_trades(ws, c) for name, c in COST_SCENARIOS.items()}
    main = trades[PRIMARY_COST]
    empty = main.empty
    return main, {
        "releases": len(ws),
        "primary_costs": summarise([] if empty else main.pnl),
        "atr_units": summarise([] if empty else main.pnl_atr),
        "by_cost": {k: summarise([] if v.empty else v.pnl) for k, v in trades.items()},
        "by_year": {} if empty else {k: summarise(g.pnl) for k, g in main.groupby("year")},
        "by_event": {} if empty else {k: summarise(g.pnl) for k, g in main.groupby("label")},
    }


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def main():
    if "--dev" in sys.argv:
        ws = attach_refs([w for w in event_windows() if w["date"] < "2026-01-01"])
        result = evaluate(ws)[1]
        (ROOT / "results" / "dev_summary.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result["primary_costs"], indent=1))
        return
    run = "--run" in sys.argv
    if not run and "--check" not in sys.argv:
        sys.exit(__doc__)
    if run:
        if OUT.exists():
            sys.exit(f"{OUT} exists: the final tests have already been run.")
        if git("status", "--porcelain", "--", "src", "docs", "calendar"):
            sys.exit("Uncommitted changes in src, docs or calendar. Commit first.")
    data, blocked = {}, False
    for period in ("2015-2021", "2026"):
        ws, problems = load_windows(period)
        data[period] = ws
        blocked |= bool(problems)
        px = [w["px"] for w in ws]
        print(f"{period}: {len(load_events(period))} releases, {len(ws)} windows, {len(problems)} problems, "
              f"price range {np.nanmin(px):.0f}-{np.nanmax(px):.0f}")
        for p in problems[:200 if run else 8]:
            print("  ", p)
    if not run:
        return
    if blocked:
        sys.exit("Data incomplete: tests not run.")
    result, frames = {"commit": git("rev-parse", "HEAD")}, []
    for period, ws in data.items():
        tr, result[period] = evaluate(ws)
        tr.to_csv(ROOT / "results" / f"final_trades_{period}.csv", index=False)
        frames.append(tr)
    result["pooled_secondary"] = summarise(pd.concat(frames).pnl)
    result["verdict"] = verdict(result["2015-2021"]["primary_costs"])
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
