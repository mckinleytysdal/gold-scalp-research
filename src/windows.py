"""Cut tick windows around anchor times (releases, session opens) and cache them."""
import pickle
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_day, to_ms
from engine import atr_1m, mid_at

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "windows"
CACHE.mkdir(parents=True, exist_ok=True)


def cut(anchors, pre_min=65, post_min=30):
    """anchors: DataFrame with columns label, utc (naive UTC datetime).
    Returns list of dicts with tick arrays restricted to [T0-pre, T0+post]."""
    out = []
    by_day = {}
    for r in anchors.itertuples(index=False):
        by_day.setdefault(r.utc.date(), []).append(r)
    for day, rows in sorted(by_day.items()):
        dd = load_day(day)
        prev = None
        for r in rows:
            T0 = to_ms(r.utc.to_pydatetime() if hasattr(r.utc, "to_pydatetime") else r.utc)
            a, b = T0 - pre_min * 60_000, T0 + post_min * 60_000
            if dd is None:
                continue
            t = dd["t"]
            # windows that start before midnight need the previous day
            if a < t[0] - 60_000 and day.weekday() != 0:
                if prev is None:
                    prev = load_day(day - dt.timedelta(days=1))
                if prev is not None:
                    t = np.concatenate([prev["t"], dd["t"]])
                    bid = np.concatenate([prev["bid"], dd["bid"]])
                    ask = np.concatenate([prev["ask"], dd["ask"]])
                else:
                    bid, ask = dd["bid"], dd["ask"]
            else:
                bid, ask = dd["bid"], dd["ask"]
            i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
            if i1 - i0 < 50:
                continue
            w = {"label": r.label, "T0": T0, "date": day.isoformat(),
                 "t": t[i0:i1].copy(), "bid": bid[i0:i1].copy(), "ask": ask[i0:i1].copy()}
            w["atr"] = atr_1m(w["t"], w["bid"], w["ask"], T0 - 60 * 60_000, T0 - 60_000)
            w["px"] = mid_at(w["t"], w["bid"], w["ask"], T0 - 1000)
            # ticks/second just after vs well before the anchor (release check)
            n_post = np.sum((w["t"] >= T0) & (w["t"] < T0 + 60_000))
            n_pre = np.sum((w["t"] >= T0 - 30 * 60_000) & (w["t"] < T0 - 60_000)) / 29.0
            w["tick_ratio"] = n_post / max(n_pre, 1.0)
            out.append(w)
    return out


def event_windows(rebuild=False):
    f = CACHE / "events.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    ev = pd.read_csv(ROOT / "calendar" / "events.csv", parse_dates=["utc"])
    ev = ev.rename(columns={"kind": "label"})
    # merge same-time releases (e.g. PCE + GDP at 08:30) into one anchor
    ev = ev.groupby("utc", as_index=False).agg(label=("label", lambda s: "+".join(sorted(set(s)))))
    ws = cut(ev)
    f.write_bytes(pickle.dumps(ws))
    return ws
