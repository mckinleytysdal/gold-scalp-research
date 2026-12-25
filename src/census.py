"""Collect, for every grid run, the share of parameter combos with positive mean P&L in
2022-2023 and in 2024-2025, and the mechanical walk-forward OOS result.
Writes results/census.json and results/census.csv.

Usage: python src/census.py [--events]   (--events: major-release grids only)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from engine import stats
from wf import walk_forward

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEYS = {"ATL": ["align", "w", "k", "H", "sl", "tp"], "A": ["w", "k", "H", "sl", "tp"], "B": ["R", "b", "wait", "H", "sl", "tp"],
        "C": ["a", "b", "N", "k", "H", "sl", "tp"], "AT": ["align", "w", "k", "H", "sl", "tp"]}
NAMES = {"ATL": "ATL late entry (post-blackout) + trend filter", "A": "A impulse", "B": "B range breakout", "C": "C momentum burst", "AT": "AT impulse + trend filter"}

rows, chart = [], []
for f in sorted(RES.glob("grid_*.parquet")):
    parts = f.stem.split("_")[1:]
    if "--events" in sys.argv and ("sessions" in parts or "anchors" in parts):
        continue
    rule = parts[0]
    cost = "_".join(p for p in parts[1:] if p not in ("anchors", "sessions"))
    src = "sessions" if "sessions" in parts else ("all 08:30/10:00 anchors" if "anchors" in parts else "major releases")
    df = pd.read_parquet(f)
    keys = ["evset"] + KEYS[rule]
    tr = df[df.date < "2024-01-01"].groupby(keys, observed=True)["pnl"].agg(["size", "mean"])
    te = df[(df.date >= "2024-01-01") & (df.date < "2026-01-01")].groupby(keys, observed=True)["pnl"].agg(["size", "mean"])
    j = tr.join(te, how="inner", lsuffix="_tr", rsuffix="_te")
    j = j[(j.size_tr >= 20) & (j.size_te >= 10)]
    oos, picks = walk_forward(df, keys)
    st = stats(oos.pnl.values) if len(oos) else {"n": 0}
    rows.append({"rule": NAMES[rule], "anchors": src, "costs": cost, "combos": len(j),
                 "pos_train%": 100 * np.mean(j.mean_tr > 0), "pos_test%": 100 * np.mean(j.mean_te > 0),
                 "pos_both%": 100 * np.mean((j.mean_tr > 0) & (j.mean_te > 0)),
                 "wf_oos_n": st.get("n"), "wf_oos_avg$": st.get("avg$"), "wf_oos_PF": st.get("PF"),
                 "wf_oos_t": st.get("t"), "wf_oos_maxDD$": st.get("maxDD$")})
    if cost == "base":
        chart.append([f"{NAMES[rule]} | {src}", rows[-1]["pos_train%"], rows[-1]["pos_test%"]])
out = pd.DataFrame(rows)
out.to_csv(RES / "census.csv", index=False)
(RES / "census.json").write_text(json.dumps(chart))
pd.set_option("display.width", 250)
print(out.round(2).to_string())
