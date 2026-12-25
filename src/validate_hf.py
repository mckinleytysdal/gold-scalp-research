"""Check the Hugging Face mirror against hours we downloaded ourselves from Dukascopy."""
import datetime as dt
from pathlib import Path

import numpy as np

from data import RAW, DAYS, _decode_hour, EPOCH

n_ok = n_bad = n_cmp = 0
for p in sorted(RAW.rglob("*.bi5")):
    y, m, d, h = int(p.parts[-4]), int(p.parts[-3]), int(p.parts[-2]), int(p.stem)
    day = dt.date(y, m, d)
    cache = DAYS / f"{day.isoformat()}.npz"
    if not cache.exists() or p.stat().st_size == 0:
        continue
    base = int((dt.datetime(y, m, d) - EPOCH).total_seconds() * 1000)
    r = _decode_hour(p, base + h * 3600_000)
    if r is None:
        continue
    t, bid, ask = r[0], r[1], r[2]
    z = np.load(cache)
    sel = (z["t"] >= base + h * 3600_000) & (z["t"] < base + (h + 1) * 3600_000)
    n_cmp += 1
    same = sel.sum() == len(t) and np.array_equal(z["t"][sel], t) and \
        np.allclose(z["bid"][sel], bid, atol=1e-6) and np.allclose(z["ask"][sel], ask, atol=1e-6)
    if same:
        n_ok += 1
    else:
        n_bad += 1
        print("MISMATCH", day, h, "dukascopy", len(t), "mirror", int(sel.sum()))
print(f"compared {n_cmp} hours: identical {n_ok}, different {n_bad}")
