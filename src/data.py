"""Tick data access: decode Dukascopy .bi5 hourly files into per-day arrays.

Each day (UTC calendar date) is cached as data/days/YYYY-MM-DD.npz holding
  t   int64  epoch milliseconds (UTC)
  bid float64 USD/oz
  ask float64 USD/oz
  bv, av float32 top-of-book volumes as reported by Dukascopy (millions)
"""
import lzma
import datetime as dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DAYS = ROOT / "data" / "days"
DAYS.mkdir(parents=True, exist_ok=True)

REC = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("av", ">f4"), ("bv", ">f4")])
PRICE_DIV = 1000.0  # XAUUSD points are 0.001 USD
EPOCH = dt.datetime(1970, 1, 1)


def _decode_hour(path: Path, hour_start_ms: int):
    b = path.read_bytes()
    if not b:
        return None
    try:
        raw = lzma.decompress(b)
    except lzma.LZMAError:
        return None
    a = np.frombuffer(raw, dtype=REC)
    if len(a) == 0:
        return None
    return (hour_start_ms + a["ms"].astype(np.int64),
            a["bid"].astype(np.float64) / PRICE_DIV,
            a["ask"].astype(np.float64) / PRICE_DIV,
            a["bv"].astype(np.float32), a["av"].astype(np.float32))


def raw_complete(day: dt.date) -> bool:
    d = RAW / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}"
    if not d.exists():
        return False
    wd = day.weekday()
    need = []
    for h in range(24):
        weekend = (wd == 5) or (wd == 4 and h >= 22) or (wd == 6 and h < 21)
        if not weekend:
            need.append(h)
    return all((d / f"{h:02d}.bi5").exists() for h in need)


def load_day(day: dt.date, rebuild: bool = False):
    """Return dict(t, bid, ask, bv, av) for a UTC date, or None if no data."""
    cache = DAYS / f"{day.isoformat()}.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache)
        if len(z["t"]) == 0:
            return None
        return {k: z[k] for k in z.files}
    d = RAW / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}"
    parts = []
    base = int((dt.datetime(day.year, day.month, day.day) - EPOCH).total_seconds() * 1000)
    for h in range(24):
        p = d / f"{h:02d}.bi5"
        if p.exists():
            r = _decode_hour(p, base + h * 3600_000)
            if r is not None:
                parts.append(r)
    if parts:
        out = {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(["t", "bid", "ask", "bv", "av"])}
        # drop crossed / broken quotes
        ok = (out["ask"] >= out["bid"]) & (out["bid"] > 0)
        out = {k: v[ok] for k, v in out.items()}
    else:
        out = {k: np.array([], dtype=np.float64) for k in ["t", "bid", "ask", "bv", "av"]}
        out["t"] = out["t"].astype(np.int64)
    if raw_complete(day):
        np.savez(cache, **out)
    return out if len(out["t"]) else None


def to_ms(ts: dt.datetime) -> int:
    """naive-UTC or tz-aware datetime -> epoch ms"""
    if ts.tzinfo is not None:
        ts = ts.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return int((ts - EPOCH).total_seconds() * 1000)


def from_ms(ms: int) -> dt.datetime:
    return EPOCH + dt.timedelta(milliseconds=int(ms))
