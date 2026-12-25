"""Per-day context features from the 1-second grids (all known before the trading window).

asia_rng   : high-low of mid 00:00-07:00 UTC
asia_x     : asia_rng / median asia_rng of previous 20 trading days
prev_rng   : previous day's full high-low
prev_x     : prev_rng / median of the 20 days before it
gap        : |first mid of the day - last mid of previous trading day|, in units of 20d median daily range
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from sec_grid import load

ROOT = Path(__file__).resolve().parents[1]


def build():
    rows = []
    d = dt.date(2022, 1, 1)
    while d <= dt.date(2026, 11, 30):
        if d.weekday() < 5:
            r = load(d)
            if r is not None:
                mid = r[0]
                ok = np.isfinite(mid)
                if ok.sum() > 3600:
                    a = mid[: 7 * 3600]
                    a = a[np.isfinite(a)]
                    rows.append({"date": d.isoformat(), "first": mid[ok][0], "last": mid[ok][-1],
                                 "hi": np.nanmax(mid), "lo": np.nanmin(mid),
                                 "asia_rng": (a.max() - a.min()) if len(a) > 600 else np.nan})
        d += dt.timedelta(days=1)
    df = pd.DataFrame(rows)
    df["rng"] = df.hi - df.lo
    med = df.rng.rolling(20, min_periods=10).median().shift(1)
    df["prev_rng"] = df.rng.shift(1)
    df["prev_x"] = df.prev_rng / df.rng.rolling(20, min_periods=10).median().shift(2)
    df["asia_x"] = df.asia_rng / df.asia_rng.rolling(20, min_periods=10).median().shift(1)
    df["gap"] = (df["first"] - df["last"].shift(1)).abs() / med
    df["med_rng"] = med
    df.to_csv(ROOT / "results" / "day_features.csv", index=False)
    return df


if __name__ == "__main__":
    df = build()
    print(df[["asia_x", "prev_x", "gap"]].describe().round(2))
