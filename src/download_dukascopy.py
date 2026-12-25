"""Download Dukascopy XAUUSD tick data (hourly .bi5 files) into data/raw.

Usage: python src/download_dukascopy.py START END [rate_per_sec]

Polite, resumable downloader. datafeed.dukascopy.com answers HTTP 429 when
requests come too fast, so one global rate limiter paces all requests and
backs off (and slows down) on every 429.

Order of downloads (so research can start before everything is in):
  1. hours around scheduled releases (calendar/events.csv)
  2. London open (06-09 UTC) and NY open (12-16 UTC) hours on every weekday
  3. everything else
Files: data/raw/YYYY/MM/DD/HH.bi5 (month 1-based). Empty file = no data (404).
"""
import sys
import time
import threading
import datetime as dt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://datafeed.dukascopy.com/datafeed/XAUUSD/{y:04d}/{m0:02d}/{d:02d}/{h:02d}h_ticks.bi5"


def all_hours(start: dt.date, end: dt.date):
    t = dt.datetime(start.year, start.month, start.day)
    stop = dt.datetime(end.year, end.month, end.day, 23)
    while t <= stop:
        wd = t.weekday()
        weekend = (wd == 5) or (wd == 4 and t.hour >= 22) or (wd == 6 and t.hour < 21)
        if not weekend:
            yield t
        t += dt.timedelta(hours=1)


def path_for(t):
    return RAW / f"{t.year:04d}" / f"{t.month:02d}" / f"{t.day:02d}" / f"{t.hour:02d}.bi5"


class Pacer:
    def __init__(self, rate):
        self.rate = rate
        self.lock = threading.Lock()
        self.next = time.time()
        self.pause_until = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            start = max(now, self.next, self.pause_until)
            self.next = start + 1.0 / self.rate
        time.sleep(max(0.0, start - time.time()))

    def got_429(self):
        with self.lock:
            self.rate = max(0.2, self.rate * 0.7)
            self.pause_until = time.time() + 120
            print(time.strftime("%H:%M:%S"), f"429 -> pause 120s, rate now {self.rate:.2f}/s", flush=True)

    def ok(self, base):
        with self.lock:
            self.rate = min(base, self.rate * 1.002)


def main():
    start = dt.date.fromisoformat(sys.argv[1])
    end = dt.date.fromisoformat(sys.argv[2])
    base_rate = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    hrs = list(all_hours(start, end))
    ev = pd.read_csv(ROOT / "calendar" / "events.csv", parse_dates=["utc"])
    p1 = set()
    for u in ev["utc"]:
        for k in range(-2, 2):
            p1.add((u + pd.Timedelta(hours=k)).floor("h").to_pydatetime())
    def prio(t):
        if t in p1:
            return 0
        if t.hour in (6, 7, 8, 12, 13, 14, 15):
            return 1
        return 2
    todo = [t for t in hrs if not path_for(t).exists()]
    todo.sort(key=lambda t: (prio(t), t))
    # optional: hours listed in a file ("YYYY-MM-DD,HH" per line) go first, in file order
    lst = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--list=")), None)
    if lst:
        first = []
        for line in Path(lst).read_text().split():
            d, h = line.split(",")
            t = dt.datetime.fromisoformat(d) + dt.timedelta(hours=int(h))
            if not path_for(t).exists():
                first.append(t)
        seen = set(first)
        todo = first + [t for t in todo if t not in seen]
        print(f"{len(first)} listed hours first", flush=True)
    print(f"{len(hrs)} hours in range, {len(todo)} to fetch "
          f"(p0={sum(prio(t)==0 for t in todo)}, p1={sum(prio(t)==1 for t in todo)})", flush=True)
    pacer = Pacer(base_rate)
    local = threading.local()
    counts = {"ok": 0, "404": 0, "fail": 0}
    t0 = time.time()

    def fetch(t):
        if not hasattr(local, "s"):
            local.s = requests.Session(); local.s.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-backtest"
        out = path_for(t)
        url = URL.format(y=t.year, m0=t.month - 1, d=t.day, h=t.hour)
        for attempt in range(20):
            pacer.wait()
            try:
                r = local.s.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(5)
                continue
            if r.status_code == 429:
                pacer.got_429()
                continue
            if r.status_code in (200, 404):
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(r.content if r.status_code == 200 else b"")
                tmp.replace(out)
                pacer.ok(base_rate)
                return "ok" if r.status_code == 200 else "404"
            time.sleep(5)
        return "fail"

    with ThreadPoolExecutor(3) as ex:
        for n, res in enumerate(ex.map(fetch, todo), 1):
            counts[res] += 1
            if n % 100 == 0:
                el = time.time() - t0
                print(f"{n}/{len(todo)} {counts} {el:.0f}s {n/el:.2f}/s rate={pacer.rate:.2f}", flush=True)
    print("done", counts, flush=True)


if __name__ == "__main__":
    main()
