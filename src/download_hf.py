"""Download the Hugging Face mirror of Dukascopy XAUUSD ticks (CarlosSilva1/xauusd-ticks,
CC-BY-4.0, 2021-05-24 .. 2026-05-24) month by month into data/hf/YYYY-MM/.
Then convert to per-day caches in data/days (same format as data.py).

Usage: python src/download_hf.py 2022-01 2026-05
The mirror is validated against our own Dukascopy downloads in src/validate_hf.py.
"""
import sys
import time
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data" / "hf"
DAYS = ROOT / "data" / "days"
API = "https://huggingface.co/api/datasets/CarlosSilva1/xauusd-ticks/tree/main/year%3D{y}/month%3D{m:02d}"
FILE = "https://huggingface.co/datasets/CarlosSilva1/xauusd-ticks/resolve/main/{path}"


def months(a, b):
    y, m = map(int, a.split("-"))
    y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def get(url, **kw):
    for i in range(8):
        try:
            r = requests.get(url, timeout=120, **kw)
            if r.status_code == 200:
                return r
            print("status", r.status_code, url, flush=True)
        except requests.RequestException as e:
            print("err", e, flush=True)
        time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def main():
    a, b = sys.argv[1], sys.argv[2]
    for y, m in months(a, b):
        d = HF / f"{y:04d}-{m:02d}"
        d.mkdir(parents=True, exist_ok=True)
        files = get(API.format(y=y, m=m)).json()
        for f in files:
            out = d / Path(f["path"]).name
            if out.exists() and out.stat().st_size == f["size"]:
                continue
            r = get(FILE.format(path=f["path"]))
            out.write_bytes(r.content)
        # convert month -> days
        tab = pd.concat([pq.read_table(p).to_pandas() for p in sorted(d.glob("*.parquet"))])
        tab = tab.sort_values("timestamp", kind="stable")
        ms = tab["timestamp"].values.astype("datetime64[ms]").astype(np.int64)
        day = tab["timestamp"].dt.date.values
        for dd in sorted(set(day)):
            sel = day == dd
            out = {"t": ms[sel], "bid": tab["bid_price"].values[sel].astype(np.float64),
                   "ask": tab["ask_price"].values[sel].astype(np.float64),
                   "bv": tab["bid_volume"].values[sel].astype(np.float32),
                   "av": tab["ask_volume"].values[sel].astype(np.float32)}
            ok = (out["ask"] >= out["bid"]) & (out["bid"] > 0)
            out = {k: v[ok] for k, v in out.items()}
            np.savez(DAYS / f"{dd.isoformat()}.npz", **out)
        print(f"{y}-{m:02d}: {len(files)} files, {len(tab):,} ticks, {len(set(day))} days", flush=True)


if __name__ == "__main__":
    main()
