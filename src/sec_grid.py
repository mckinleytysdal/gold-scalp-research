"""Resample every day of ticks onto a 1-second grid (as-of last quote in each second).

data/sec/YYYY-MM-DD.npz:
  mid  float64[86400]  mid at end of each UTC second (NaN before first quote)
  spr  float32[86400]  ask-bid at end of each second
  n    int16[86400]    number of quote updates within the second
"""
import sys
import datetime as dt
from pathlib import Path

import numpy as np

from data import load_day, to_ms

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "data" / "sec"
SEC.mkdir(parents=True, exist_ok=True)


def build(day: dt.date, force=False):
    out = SEC / f"{day.isoformat()}.npz"
    if out.exists() and not force:
        return True
    d = load_day(day)
    if d is None or len(d["t"]) < 1000:
        return False
    base = to_ms(dt.datetime(day.year, day.month, day.day))
    sec = ((d["t"] - base) // 1000).astype(np.int64)
    sec = np.clip(sec, 0, 86399)
    mid = 0.5 * (d["bid"] + d["ask"])
    spr = (d["ask"] - d["bid"]).astype(np.float32)
    n = np.bincount(sec, minlength=86400).astype(np.int16)
    # last tick index within each second
    last = np.full(86400, -1, np.int64)
    last[sec] = np.arange(len(sec))  # later ticks overwrite earlier ones
    # forward-fill
    idx = np.maximum.accumulate(last)
    m = np.where(idx >= 0, mid[np.maximum(idx, 0)], np.nan)
    s = np.where(idx >= 0, spr[np.maximum(idx, 0)], np.nan).astype(np.float32)
    np.savez(out, mid=m, spr=s, n=n)
    return True


def load(day: dt.date):
    f = SEC / f"{day.isoformat()}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return z["mid"], z["spr"], z["n"]


if __name__ == "__main__":
    a = dt.date.fromisoformat(sys.argv[1])
    b = dt.date.fromisoformat(sys.argv[2])
    d, k = a, 0
    while d <= b:
        if d.weekday() != 5 and build(d):
            k += 1
        d += dt.timedelta(days=1)
    print("built", k, "days")
