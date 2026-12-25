"""Prop-firm-compatible "pre-position" test (exploratory, outside the 10 s-2 min brief):
open BEFORE the news blackout, in the direction of (or against) the pre-release drift,
hold through the release, close AFTER the blackout.

entry decided at T0 - X s (X > blackout), exit decided at T0 + Y s.
direction: sign(mid(T0-X-1s) - ref) where ref = mid 15 / 60 min earlier or UTC-day open
(all reference prices lie before the entry time, so no look-ahead), optionally faded.
Usage: python src/preposition.py [dev|presample|holdout]
"""
import sys
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from engine import COST_SCENARIOS, exec_trade, mid_at, stats
from windows import event_windows
from grid_events import attach_refs

ROOT = Path(__file__).resolve().parents[1]
XS = [130, 330, 630]
YS = [125, 305, 605]
REFS = ["p15", "p60", "pday", "all3"]


def trades(ws, costs, X, Y, ref, fade):
    out = []
    for w in ws:
        T0 = w["T0"]
        te = T0 - X * 1000
        p = mid_at(w["t"], w["bid"], w["ask"], te - 1000)
        if ref == "all3":
            s = [np.sign(p - w[k]) for k in ("p15", "p60", "pday")]
            if not (s[0] == s[1] == s[2]) or s[0] == 0:
                continue
            d = int(s[0])
        else:
            d = int(np.sign(p - w[ref]))
            if d == 0:
                continue
        if fade:
            d = -d
        pnl, *_ = exec_trade(w["t"], w["bid"], w["ask"], np.int64(te), d, np.int64((X + Y) * 1000), 0.0, 0.0,
                             costs.latency_ms, costs.slip, costs.comm, costs.spread_mult, costs.tp_through,
                             costs.fixed_spread)
        if np.isfinite(pnl):
            out.append({"date": w["date"], "label": w["label"], "dir": d, "pnl": pnl})
    return pd.DataFrame(out)


def main():
    from studio_batch import batch
    with batch("gold-preposition") as job:
        _study(job)


def _study(job):
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if which == "presample":
        from candidate import presample_windows
        ws = presample_windows()
    else:
        ws = attach_refs(event_windows())
        ws = [w for w in ws if (w["date"] >= "2026-01-01") == (which == "holdout")]
    rows = []
    for kinds in (["CPI"], ["NFP"], ["CPI", "NFP"], ["FOMC"]):
        sel = [w for w in ws if any(k in w["label"].split("+") for k in kinds)]
        for X, Y, ref, fade in itertools.product(XS, YS, REFS, [False, True]):
            job.check()
            for cname in ("base", "futures_mgc"):
                tr = trades(sel, COST_SCENARIOS[cname], X, Y, ref, fade)
                if len(tr) < 5:
                    continue
                s = stats(tr.pnl.values)
                rows.append({"events": "+".join(kinds), "X": X, "Y": Y, "ref": ref, "fade": fade, "cost": cname,
                             "n": s["n"], "avg": s["avg$"], "win": s["win%"], "t": s["t"], "PF": s["PF"]})
    df = pd.DataFrame(rows)
    job.check(force=True)
    df.to_csv(ROOT / "results" / f"preposition_{which}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"{which}: {len(df)} cells; share with avg>0 (base): {np.mean(df[df.cost=='base'].avg > 0):.1%}")
    print(df[df.cost == "base"].sort_values("t", ascending=False).head(15).round(2).to_string())
    print(df[df.cost == "base"].sort_values("t").head(5).round(2).to_string())


if __name__ == "__main__":
    main()
