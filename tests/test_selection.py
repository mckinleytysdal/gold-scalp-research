"""Tests for the deflated Sharpe ratio (run: python tests/test_selection.py). Uses no market data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from selection_check import deflated_sharpe, expected_max_sharpe  # noqa: E402

rng = np.random.default_rng(0)
# the formula should match the simulated average maximum of N standard normals
for n in (10, 100, 1000):
    simulated = rng.normal(size=(4000, n)).max(axis=1).mean()
    assert abs(expected_max_sharpe(1.0, n) - simulated) < 0.07, (n, simulated)

x = rng.normal(0.8, 1.0, 50)
scores = [deflated_sharpe(x, 0.3, n) for n in (2, 10, 100, 1000)]
assert all(a > b for a, b in zip(scores, scores[1:])), "more trials must lower the score"
assert all(0 <= s <= 1 for s in scores)
print("all selection tests passed")
