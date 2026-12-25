"""Build calendar/events.csv: one row per scheduled release with its UTC timestamp.

Source dates: calendar/raw_events.txt (compiled from BLS, BEA and Federal Reserve
schedules; see report for URLs). Times: CPI/NFP/PCE/GDP 08:30 New York time,
FOMC statement 14:00 New York time, 'PCE10' = PCE released at 10:00 New York time
(post-shutdown releases).
"""
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
TIMES = {"CPI": (8, 30), "NFP": (8, 30), "PCE": (8, 30), "GDP": (8, 30), "FOMC": (14, 0), "PCE10": (10, 0)}


def build():
    rows = []
    for line in (ROOT / "calendar" / "raw_events.txt").read_text().split():
        kind, d = line.split(",")
        day = dt.date.fromisoformat(d)
        hh, mm = TIMES[kind]
        local = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=NY)
        utc = local.astimezone(dt.timezone.utc).replace(tzinfo=None)
        rows.append({"kind": "PCE" if kind == "PCE10" else kind, "date": d, "ny_time": f"{hh:02d}:{mm:02d}",
                     "utc": utc.isoformat(sep=" ")})
    df = pd.DataFrame(rows).sort_values("utc").reset_index(drop=True)
    df.to_csv(ROOT / "calendar" / "events.csv", index=False)
    return df


if __name__ == "__main__":
    df = build()
    print(df.groupby("kind").size())
    print(df.head())
