"""Descriptive study: does the first post-release move continue? (mid prices, no costs)

For each release T0 and look window w (s): initial move m = mid(T0+w) - mid(T0-1s).
Continuation over hold H after a 300 ms reaction delay:
  c = sign(m) * (mid(T0+w+0.3+H) - mid(T0+w+0.3))
Prints mean c, % c>0, and the mean round-trip spread at entry, by event type and |m|/ATR bucket.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from windows import event_windows
from engine import mid_at

W = [1, 2, 3, 5, 10, 15, 20, 30, 45, 60]
H = [10, 30, 60, 120]


def main():
    from studio_batch import batch
    with batch("gold-events") as job:
        _study(job)


def _study(job):
    ws = [w for w in event_windows(rebuild="--rebuild" in sys.argv) if w["date"] < "2026-01-01"]  # 2026 = holdout
    rows = []
    for w in ws:
        job.check()
        t, b, a, T0 = w["t"], w["bid"], w["ask"], w["T0"]
        p0 = w["px"]
        for ws_ in W:
            te = T0 + ws_ * 1000
            m = mid_at(t, b, a, te) - p0
            j = np.searchsorted(t, te + 300)
            if j >= len(t):
                continue
            spread = a[j] - b[j]
            e = 0.5 * (a[j] + b[j])
            for h in H:
                x = mid_at(t, b, a, t[j] + h * 1000)
                rows.append({"date": w["date"], "label": w["label"], "w": ws_, "H": h, "m": m,
                             "atr": w["atr"], "mA": abs(m) / w["atr"], "c": np.sign(m) * (x - e),
                             "spread": spread, "ratio": w["tick_ratio"]})
    df = pd.DataFrame(rows)
    df["year"] = df["date"].str[:4]
    job.check(force=True)
    df.to_parquet(Path(__file__).resolve().parents[1] / "results" / "study_events.parquet")
    pd.set_option("display.width", 200)
    print("events:", df["date"].nunique(), "| low tick-ratio (<2) anchors:")
    print(df[(df.w == 1) & (df.H == 10) & (df.ratio < 2)][["date", "label", "ratio"]].to_string())
    df["bucket"] = pd.cut(df["mA"], [0, 0.5, 1, 2, 4, 1e9])
    for H_ in H:
        g = df[df.H == H_].groupby(["w"]).agg(n=("c", "size"), mean_c=("c", "mean"),
                                                 pct_pos=("c", lambda s: 100 * (s > 0).mean()),
                                                 spread=("spread", "mean"))
        print(f"\nHold {H_}s, all events (zero-cost continuation, $/oz)\n", g.round(3).T.to_string())
    print("\nBy |m|/ATR bucket, w=5s/10s/30s, H=30s and 60s")
    for w_ in [5, 10, 30]:
        for H_ in [30, 60]:
            g = df[(df.w == w_) & (df.H == H_)].groupby("bucket", observed=True).agg(
                n=("c", "size"), mean_c=("c", "mean"), pct=("c", lambda s: 100 * (s > 0).mean()))
            print(f"w={w_} H={H_}:", g.round(3).to_dict("index"))
    print("\nBy event type, w=10 H=60")
    g = df[(df.w == 10) & (df.H == 60)].groupby("label").agg(n=("c", "size"), mean_c=("c", "mean"),
                                                             pct=("c", lambda s: 100 * (s > 0).mean()),
                                                             absm=("m", lambda s: s.abs().mean()))
    print(g.round(3).to_string())
    print("\nBy year, w=10 H=60")
    g = df[(df.w == 10) & (df.H == 60)].groupby("year").agg(n=("c", "size"), mean_c=("c", "mean"),
                                                            pct=("c", lambda s: 100 * (s > 0).mean()),
                                                            spread=("spread", "mean"))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
