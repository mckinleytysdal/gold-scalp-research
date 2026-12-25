"""Generic release anchors: every weekday at 08:30 and 10:00 New York time, plus FOMC
14:00 statement and 14:30 press conference. Major releases are labelled from
calendar/events.csv; other weekday anchors are labelled x0830 / x1000 (on many of
those days a smaller US release is published: jobless claims, PPI, retail sales,
durable goods, ISM, JOLTS, UMich ...; on days without one the impulse filter
simply finds no trade).

Light windows: ticks only for [T0-2 min, T0+25 min]; ATR and reference prices come
from the 1-second grid so thousands of anchors fit in memory.
"""
import pickle
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data import load_day, to_ms
from engine import mid_at
from sec_grid import load as load_sec

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
CACHE = ROOT / "data" / "windows"


def ny_to_utc(d, hh, mm):
    return dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).astimezone(dt.timezone.utc).replace(tzinfo=None)


def anchor_list(start=dt.date(2022, 1, 3), end=dt.date(2026, 11, 30)):
    ev = pd.read_csv(ROOT / "calendar" / "events.csv", parse_dates=["utc"])
    lab = {}
    for r in ev.itertuples():
        lab.setdefault(r.utc.to_pydatetime(), set()).add(r.kind)
    fomc = {r.utc.date() for r in ev.itertuples() if r.kind == "FOMC"}
    rows = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            for hh, mm, other in [(8, 30, "x0830"), (10, 0, "x1000")]:
                u = ny_to_utc(d, hh, mm)
                rows.append({"utc": u, "label": "+".join(sorted(lab.get(u, {other})))})
            if d in fomc:
                rows.append({"utc": ny_to_utc(d, 14, 0), "label": "FOMC"})
                rows.append({"utc": ny_to_utc(d, 14, 30), "label": "FOMCpc"})
        d += dt.timedelta(days=1)
    return pd.DataFrame(rows)


LON = ZoneInfo("Europe/London")


def session_list(start=dt.date(2022, 1, 3), end=dt.date(2026, 11, 30)):
    """London open 08:00 London time, COMEX gold open 08:20 NY, NYSE open 09:30 NY.
    Labels carry the day type: big Asian range (asia_x >= 1.5) / Monday gap (gap >= 0.25)."""
    feats = pd.read_csv(ROOT / "results" / "day_features.csv").set_index("date")
    rows = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            f = feats.loc[d.isoformat()] if d.isoformat() in feats.index else None
            tag = ""
            if f is not None and f.asia_x >= 1.5:
                tag += "+asiaX"
            if f is not None and f.gap >= 0.25:
                tag += "+gap"
            lon = dt.datetime(d.year, d.month, d.day, 8, 0, tzinfo=LON).astimezone(dt.timezone.utc).replace(tzinfo=None)
            rows.append({"utc": lon, "label": "LON" + tag})
            rows.append({"utc": ny_to_utc(d, 8, 20), "label": "COMEX" + tag})
            rows.append({"utc": ny_to_utc(d, 9, 30), "label": "NYSE" + tag})
        d += dt.timedelta(days=1)
    return pd.DataFrame(rows)


def fix_list(start=dt.date(2022, 1, 3), end=dt.date(2026, 11, 30)):
    """Gold-specific clock events: LBMA gold auction 10:30 and 15:00 London,
    COMEX settlement window start 13:28 New York, CME daily close 17:00 New York."""
    rows = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            for hh, mm, lab in [(10, 30, "AMfix"), (15, 0, "PMfix")]:
                u = dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=LON).astimezone(dt.timezone.utc).replace(tzinfo=None)
                rows.append({"utc": u, "label": lab})
            rows.append({"utc": ny_to_utc(d, 13, 28), "label": "settle"})
            rows.append({"utc": ny_to_utc(d, 16, 59), "label": "close"})
        d += dt.timedelta(days=1)
    return pd.DataFrame(rows)


def windows(rebuild=False, kind="anchors"):
    f = CACHE / f"{kind}.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    an = {"anchors": anchor_list, "sessions": session_list, "fix": fix_list}[kind]()
    out = []
    cur_day, dd, sec = None, None, None
    for r in an.itertuples():
        day = r.utc.date()
        if day != cur_day:
            cur_day, dd, sec = day, load_day(day), load_sec(day)
        if dd is None or sec is None:
            continue
        T0 = to_ms(r.utc)
        t = dd["t"]
        i0, i1 = np.searchsorted(t, T0 - 120_000), np.searchsorted(t, T0 + 1_500_000)
        if i1 - i0 < 50:
            continue
        mid1 = sec[0]
        s0 = r.utc.hour * 3600 + r.utc.minute * 60
        seg = mid1[s0 - 3600: s0 - 60].reshape(-1, 60)
        rng = np.nanmax(seg, axis=1) - np.nanmin(seg, axis=1)
        atr = np.nanmean(rng) if np.isfinite(rng).sum() > 30 else np.nan
        w = {"label": r.label, "T0": T0, "date": day.isoformat(),
             "t": t[i0:i1].copy(), "bid": dd["bid"][i0:i1].copy(), "ask": dd["ask"][i0:i1].copy(),
             "atr": atr, "p15": mid1[s0 - 900], "p60": mid1[s0 - 3600]}
        ok = np.flatnonzero(np.isfinite(mid1))
        w["pday"] = mid1[ok[0]] if len(ok) else np.nan
        w["px"] = mid_at(w["t"], w["bid"], w["ask"], T0 - 1000)
        out.append(w)
    f.write_bytes(pickle.dumps(out))
    return out


if __name__ == "__main__":
    import sys
    ws = windows(rebuild=True, kind=sys.argv[1] if len(sys.argv) > 1 else "anchors")
    print(len(ws), "anchor windows")
    print(pd.Series([w["label"] for w in ws]).value_counts().head(20))
