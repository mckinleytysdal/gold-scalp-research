"""Map of short-horizon continuation after momentum bursts, all hours, development period.

Burst at second s: z = (mid[s] - mid[s-N]) / sigma_N(s) with |z| >= k, where
sigma_N = sqrt(N) * rms of 1-second mid changes over the trailing 30 minutes.
After a burst fires, that (N, k) detector is silent for 120 s (no overlapping events).
Outcome with a 1-second reaction delay: f_H = sign * (mid[s+1+H] - mid[s+1]).
Cost proxy: (spr[s+1] + spr[s+1+H]) / 2 = round-trip spread at quoted prices.

Output: results/bursts.parquet (one row per burst) + printed tables.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from sec_grid import load

ROOT = Path(__file__).resolve().parents[1]
NS = [5, 10, 30, 60]
KS = [3, 4, 5, 6, 8]
HS = [10, 30, 60, 120]
REFRACT = 120


def bursts_for_day(day, ev_secs):
    r = load(day)
    if r is None:
        return []
    mid, spr, n = r
    d1 = np.diff(mid, prepend=np.nan)
    d1 = np.where(np.isfinite(d1), d1, 0.0)
    c2 = np.cumsum(d1 * d1)
    W = 1800
    rms = np.full(86400, np.nan)
    rms[W:] = np.sqrt((c2[W:] - c2[:-W]) / W)
    out = []
    for N in NS:
        r_ = np.full(86400, np.nan)
        r_[N:] = mid[N:] - mid[:-N]
        z = r_ / (np.sqrt(N) * rms)
        for k in KS:
            cand = np.flatnonzero(np.abs(z) >= k)
            last = -10**9
            for s in cand:
                if s - last < REFRACT or s + 1 + max(HS) >= 86400:
                    continue
                if rms[s] <= 0 or not np.isfinite(mid[s + 1]):
                    continue
                last = s
                sg = np.sign(z[s])
                first = np.flatnonzero(np.isfinite(mid))[0]
                nwin = n[max(0, s - N + 1): s + 1].sum() / N
                nbase = n[max(0, s - 1800): s - N + 1].mean() if s - N + 1 > 60 else np.nan
                row = {"date": day.isoformat(), "sec": int(s), "N": N, "k": k, "z": float(z[s]),
                       "al1h": float(sg * np.sign(mid[s - N] - mid[max(first, s - 3600)])) if s >= 3600 else 0.0,
                       "al15": float(sg * np.sign(mid[s - N] - mid[max(first, s - 900)])) if s >= 900 else 0.0,
                       "alday": float(sg * np.sign(mid[s - N] - mid[first])),
                       "tickx": float(nwin / nbase) if nbase and nbase > 0 else np.nan,
                       "move": float(r_[s]), "sig1": float(rms[s]), "spr0": float(spr[s + 1]),
                       "ev": int(any(abs(s - e) <= 600 for e in ev_secs))}
                for H in HS:
                    row[f"f{H}"] = float(sg * (mid[s + 1 + H] - mid[s + 1]))
                    row[f"c{H}"] = float(0.5 * (spr[s + 1] + spr[s + 1 + H]))
                out.append(row)
    return out


def main():
    from studio_batch import batch
    with batch("gold-bursts") as job:
        _study(job)


def _study(job):
    ev = pd.read_csv(ROOT / "calendar" / "events.csv", parse_dates=["utc"])
    ev_by_day = {}
    for u in ev.utc:
        ev_by_day.setdefault(u.date(), []).append(u.hour * 3600 + u.minute * 60)
    rows = []
    d = dt.date(2022, 1, 3)
    while d < dt.date(2026, 1, 1):  # 2026 is holdout
        job.check()
        if d.weekday() < 5:
            rows += bursts_for_day(d, ev_by_day.get(d, []))
        d += dt.timedelta(days=1)
    df = pd.DataFrame(rows)
    df["hour"] = df.sec // 3600
    job.check(force=True)
    df.to_parquet(ROOT / "results" / "bursts.parquet")
    pd.set_option("display.width", 250)
    print(len(df), "bursts")
    for H in [30, 60]:
        g = df.groupby(["N", "k"]).agg(n=("z", "size"), f=(f"f{H}", "mean"), c=(f"c{H}", "mean"),
                                        win=(f"f{H}", lambda s: (s > 0).mean()))
        g["f-c"] = g.f - g.c
        print(f"\nH={H}s all hours\n", g.round(3).to_string())
    g = df[(df.N == 10) & (df.k == 5)].groupby("hour").agg(n=("z", "size"), f30=("f30", "mean"),
                                                           f60=("f60", "mean"), c60=("c60", "mean"))
    print("\nN=10 k=5 by UTC hour\n", g.round(3).to_string())
    g = df[(df.N == 10) & (df.k == 5)].groupby("ev").agg(n=("z", "size"), f30=("f30", "mean"),
                                                         f60=("f60", "mean"), c60=("c60", "mean"))
    print("\nN=10 k=5 by event-proximity\n", g.round(3).to_string())


if __name__ == "__main__":
    main()
