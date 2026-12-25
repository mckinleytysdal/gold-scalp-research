"""Grid search + walk-forward for release-time rules A, B, C.

Usage: python src/grid_events.py [A|B|C|all]
Writes results/grid_<rule>.parquet (every trade of every combo, base costs)
and prints walk-forward picks and pooled out-of-sample stats.
"""
import sys
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine import COST_SCENARIOS, stats
from rules import run, signal_A, signal_B, signal_C
from windows import event_windows
from wf import walk_forward, HOLDOUT

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

HOLDS = [10, 20, 30, 45, 60, 90, 120]
SLS = [0, 0.5, 1.0, 2.0]
TPS = [0, 1.0, 2.0, 3.0]
EVENT_SETS = {
    "all": None,
    "CPI": ["CPI"], "NFP": ["NFP"], "FOMC": ["FOMC"], "PCE": ["PCE"],
    "CPI+NFP": ["CPI", "NFP"], "CPI+NFP+FOMC": ["CPI", "NFP", "FOMC"],
}
ANCHOR_SETS = {
    "all": None, "majors": ["CPI", "NFP", "FOMC", "PCE", "GDP"], "CPI+NFP": ["CPI", "NFP"],
    "x0830": ["x0830"], "x1000": ["x1000"], "all0830": ["x0830", "CPI", "NFP", "PCE", "GDP"],
    "FOMC+pc": ["FOMC", "FOMCpc"],
}
FIX_SETS = {"all": None, "AMfix": ["AMfix"], "PMfix": ["PMfix"], "settle": ["settle"], "close": ["close"]}
SESSION_SETS = {
    "all": None, "LON": ["LON"], "COMEX": ["COMEX"], "NYSE": ["NYSE"],
    "asiaX": ["asiaX"], "gap": ["gap"], "LON+asiaX": None, "COMEX+asiaX": None,
}


def tag_sets(df):
    """Duplicate trades into each event set they belong to."""
    parts = []
    sets = FIX_SETS if USE_FIX else (SESSION_SETS if USE_SESSIONS else (ANCHOR_SETS if USE_ANCHORS else EVENT_SETS))
    for name, kinds in sets.items():
        if USE_SESSIONS and "+" in name:
            a, b = name.split("+")
            sub = df[df.label.str.startswith(a) & df.label.str.contains(b)]
        elif kinds is None:
            sub = df
        else:
            sub = df[df.label.apply(lambda s: any(k in s.split("+") for k in kinds))]
        parts.append(sub.assign(evset=name))
    return pd.concat(parts, ignore_index=True)


def grid(rule, ws, costs, check=lambda: None):
    rows = []
    if rule == "A":
        # k filter applied afterwards on |m|/ATR, so simulate with k=0
        for wsec, H, sl, tp in itertools.product([1, 2, 3, 5, 10, 15, 20, 30, 45, 60], HOLDS, SLS, TPS):
            check()
            for tr in run(ws, signal_A, (wsec, 0.0), H, sl, tp, costs, fade=FADE):
                tr.update(w=wsec, H=H, sl=sl, tp=tp, mA=abs(tr["m"]) / tr["atr"])
                rows.append(tr)
        df = pd.DataFrame(rows)
        parts = [df[df.mA >= k].assign(k=k) for k in [0, 0.5, 1, 1.5, 2, 3, 4]]
        df = pd.concat(parts, ignore_index=True)
        keys = ["w", "k", "H", "sl", "tp"]
    elif rule == "B":
        for R, b, wait, H, sl, tp in itertools.product([10, 30, 60, 120], [0, 0.25, 0.5, 1.0], [60, 300],
                                                       HOLDS, SLS, TPS):
            check()
            for tr in run(ws, signal_B, (R, b, wait), H, sl, tp, costs, fade=FADE):
                tr.update(R=R, b=b, wait=wait, H=H, sl=sl, tp=tp)
                rows.append(tr)
        df = pd.DataFrame(rows)
        keys = ["R", "b", "wait", "H", "sl", "tp"]
    elif rule == "C":
        for (a, b), N, k, H, sl, tp in itertools.product([(0, 60), (0, 300), (30, 600), (60, 1200)],
                                                          [2, 5, 10, 30], [1, 2, 3, 5],
                                                          HOLDS, [0, 1.0], [0, 2.0]):
            check()
            for tr in run(ws, signal_C, (a, b, N, k), H, sl, tp, costs, fade=FADE):
                tr.update(a=a, b=b, N=N, k=k, H=H, sl=sl, tp=tp)
                rows.append(tr)
        df = pd.DataFrame(rows)
        keys = ["a", "b", "N", "k", "H", "sl", "tp"]
    elif rule == "ATL":
        # "prop-compatible" late entry: same signal/filter as AT, but measured and entered
        # only after typical prop-firm news blackouts (2 min FTMO, 5 min others, 10 min Topstep).
        ref = {w["T0"]: w for w in ws}
        for wsec, H, sl, tp in itertools.product([125, 150, 180, 240, 305, 420, 605], HOLDS, [0, 1.0], [0, 2.0]):
            check()
            for tr in run(ws, signal_A, (wsec, 0.0), H, sl, tp, costs, fade=FADE):
                w = ref[tr["T0"]]
                tr.update(w=wsec, H=H, sl=sl, tp=tp, mA=abs(tr["m"]) / tr["atr"],
                          a15=np.sign(w["px"] - w["p15"]) * tr["dir"],
                          a60=np.sign(w["px"] - w["p60"]) * tr["dir"],
                          aday=np.sign(w["px"] - w["pday"]) * tr["dir"])
                rows.append(tr)
        df = pd.DataFrame(rows)
        al = {"none": np.ones(len(df), bool), "day": df.aday > 0, "15&60": (df.a15 > 0) & (df.a60 > 0),
              "all3": (df.a15 > 0) & (df.a60 > 0) & (df.aday > 0)}
        parts = [df[(df.mA >= k) & m].assign(k=k, align=name) for k in [0, 1, 2, 4] for name, m in al.items()]
        df = pd.concat(parts, ignore_index=True)
        keys = ["align", "w", "k", "H", "sl", "tp"]
    elif rule == "AT":
        # Rule A + trend-alignment filter: the release impulse must agree with the
        # pre-release drift (mid(T0-1s) vs mid 15 min / 60 min before, and vs the UTC-day open).
        ref = {w["T0"]: w for w in ws}
        for wsec, H, sl, tp in itertools.product([1, 2, 3, 5, 10], HOLDS, SLS, TPS):
            check()
            for tr in run(ws, signal_A, (wsec, 0.0), H, sl, tp, costs, fade=FADE):
                w = ref[tr["T0"]]
                tr.update(w=wsec, H=H, sl=sl, tp=tp, mA=abs(tr["m"]) / tr["atr"],
                          a15=np.sign(w["px"] - w["p15"]) * tr["dir"],
                          a60=np.sign(w["px"] - w["p60"]) * tr["dir"],
                          aday=np.sign(w["px"] - w["pday"]) * tr["dir"])
                rows.append(tr)
        df = pd.DataFrame(rows)
        al = {"none": np.ones(len(df), bool), "15": df.a15 > 0, "60": df.a60 > 0, "day": df.aday > 0,
              "15&60": (df.a15 > 0) & (df.a60 > 0), "all3": (df.a15 > 0) & (df.a60 > 0) & (df.aday > 0)}
        parts = [df[(df.mA >= k) & m].assign(k=k, align=name) for k in [0, 1, 2, 3] for name, m in al.items()]
        df = pd.concat(parts, ignore_index=True)
        keys = ["align", "w", "k", "H", "sl", "tp"]
    df = tag_sets(df)
    return df, ["evset"] + keys


def attach_refs(ws):
    """Add pre-release reference prices: 15 and 60 min before T0, and the UTC-day open."""
    import datetime as dt
    from engine import mid_at
    from sec_grid import load
    for w in ws:
        w["p15"] = mid_at(w["t"], w["bid"], w["ask"], w["T0"] - 15 * 60_000)
        w["p60"] = mid_at(w["t"], w["bid"], w["ask"], w["T0"] - 60 * 60_000)
        r = load(dt.date.fromisoformat(w["date"]))
        if r is not None and np.isfinite(r[0]).any():
            w["pday"] = r[0][np.flatnonzero(np.isfinite(r[0]))[0]]
        else:
            w["pday"] = np.nan
    return ws


USE_ANCHORS = "--anchors" in sys.argv
USE_SESSIONS = "--sessions" in sys.argv
USE_FIX = "--fix" in sys.argv
FADE = "--fade" in sys.argv
COST = next((a.split("=")[1] for a in sys.argv if a.startswith("--cost=")), "base")


def main():
    from studio_batch import batch
    with batch("gold-grid") as job:
        _study(job)


def _study(job):
    rules = [a for a in sys.argv[1:] if not a.startswith("--")] or ["A"]
    if rules == ["all"]:
        rules = ["A", "B", "C"]
    if USE_ANCHORS or USE_SESSIONS or USE_FIX:
        from anchors import windows as anchor_windows
        kind = "fix" if USE_FIX else ("sessions" if USE_SESSIONS else "anchors")
        ws = [w for w in anchor_windows(kind=kind) if w["date"] < HOLDOUT[0]]  # holdout never used here
    else:
        ws = attach_refs([w for w in event_windows() if w["date"] < HOLDOUT[0]])  # holdout never used here
    print(f"{len(ws)} development event windows")
    for rule in rules:
        job.check()
        t0 = time.time()
        df, keys = grid(rule, ws, COST_SCENARIOS[COST], job.check)
        ncombo = df.groupby(keys, observed=True).ngroups
        print(f"\n=== Rule {rule}: {ncombo} combos, {len(df)} trade rows, {time.time()-t0:.0f}s")
        job.check(force=True)
        df.to_parquet(RES / f"grid_{rule}{'_anchors' if USE_ANCHORS else ''}{'_sessions' if USE_SESSIONS else ''}{'_fix' if USE_FIX else ''}{'_fade' if FADE else ''}_{COST}.parquet")
        oos, picks = walk_forward(df, keys)
        pd.set_option("display.width", 250)
        print(picks.to_string())
        if len(oos):
            print(f"pooled OOS ({COST} costs):", {k: round(v, 3) for k, v in stats(oos.pnl.values).items()})
        # how many combos are positive in-sample vs OOS (2024-2025), as a robustness census
        tr = df[df.date < "2024-01-01"].groupby(keys, observed=True)["pnl"].agg(["size", "mean"])
        te = df[(df.date >= "2024-01-01")].groupby(keys, observed=True)["pnl"].agg(["size", "mean"])
        j = tr.join(te, lsuffix="_tr", rsuffix="_te", how="inner")
        j = j[(j.size_tr >= 20) & (j.size_te >= 10)]
        print(f"census over {len(j)} combos: train>0 {np.mean(j.mean_tr>0):.1%}, test>0 {np.mean(j.mean_te>0):.1%},"
              f" both>0 {np.mean((j.mean_tr>0)&(j.mean_te>0)):.1%}, corr(train,test)={j.mean_tr.corr(j.mean_te):.2f}")


if __name__ == "__main__":
    main()
