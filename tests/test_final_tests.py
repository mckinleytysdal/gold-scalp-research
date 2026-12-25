"""Tests for the pre-registered runner (run: python tests/test_final_tests.py). Uses no test-period P&L."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from final_tests import GOOD_FRIDAYS, load_events, summarise, verdict  # noqa: E402

s = summarise([1.0, 2.0, 3.0])
assert abs(s["t"] - 2 / (1 / np.sqrt(3))) < 1e-12 and abs(s["p_one_sided"] - 0.0371) < 1e-3, s

rng = np.random.default_rng(0)
z = rng.normal(size=30)
z = (z - z.mean()) / z.std(ddof=1)
assert verdict(summarise(z + 1.0)) == "pass"
assert verdict(summarise(z + 0.1)) == "fail"
assert verdict(summarise(z - 1.0)) == "fail"
assert verdict(summarise((z + 1.0)[:10])) == "inconclusive"
assert summarise([])["n"] == 0

old, new = load_events("2015-2021"), load_events("2026")
assert len(old) == 168 - 4 and len(new) == 22 - 1, (len(old), len(new))
for ev in (old, new):
    ny = ev.utc.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    assert (ny.dt.strftime("%H:%M") == "08:30").all()
    assert not set(ny.dt.strftime("%Y-%m-%d")) & GOOD_FRIDAYS
print("all final-test runner tests passed")
