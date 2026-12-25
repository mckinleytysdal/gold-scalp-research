## 2. Data

| Item | Source | Coverage | Notes |
|---|---|---|---|
| XAUUSD ticks (bid/ask, ms, UTC) | Dukascopy datafeed, own download | 2015-2021 CPI/NFP days (hours 00, T0-2h..T0+1h), 2026-05-24..2026-11-30 | Paced at 0.3 req/s; Dukascopy answers HTTP 429 above ~0.5 req/s |
| XAUUSD ticks | Hugging Face mirror `CarlosSilva1/xauusd-ticks` (CC-BY-4.0) | 2021-06..2026-05-22 | Verified **tick-for-tick identical** to our own Dukascopy files on 293 overlapping hours (`src/validate_hf.py`) |
| CPI / NFP dates 2015-2021 | BLS release archives (`bls.gov/bls/news-release/cpi.htm`, `empsit.htm`) | 168 releases | Read from the archive file names |
| CPI / NFP / FOMC / PCE / GDP dates 2022-2026 | BLS, BEA and Federal Reserve schedules (compiled via Gemini, spot-checked) | 233 releases | Includes the Oct-Nov 2025 shutdown re-schedule (e.g. Sep-2025 NFP on 2025-11-20). Cross-checked against the data: every CPI/NFP minute shows a tick-rate spike |

About 1,550 trading days, ~250 million quotes. Release times: 08:30 New York (CPI, NFP, PCE, GDP), 14:00 New York (FOMC statement); converted to UTC with the America/New_York time zone (DST handled).

Dukascopy is a spot/ECN feed, not the COMEX book. Its quoted spread is ~$0.3-0.6 in normal hours and widens to $1-3 in the first seconds after a top-tier release. COMEX micro gold (MGC) normally quotes a 1-tick ($0.10) market, but nobody publishes free history of its order book, so futures-style costs below are a **modelled assumption**, not measured.

## 3. Backtester and cost model (`src/engine.py`)

Event-driven, tick-by-tick, numba-compiled. Every order:

1. is **decided** on information available at that instant (as-of quotes only);
2. **reaches the market after a latency** (default 300 ms) and fills at the first quote at or after that time, so quote gaps and stale feeds during fast markets are paid for;
3. buys at the **ask**, sells at the **bid** (or at mid ± a fixed half-spread in the futures model);
4. pays **slippage** per market fill on top (default $0.20/oz = 2 MGC ticks);
5. pays **commission** per round trip (default $0.20/oz ≈ $2 per MGC contract all-in).

Stops are monitored on the executable side and exit with latency and slippage; profit targets are resting limits that need the market to trade **through** the limit by $0.10. Time stops exit at entry fill + hold. Unit tests: `tests/test_engine.py`.

| Scenario | Latency | Slippage /side | Commission RT | Spread |
|---|---|---|---|---|
| zero (diagnostic) | 300 ms | 0 | 0 | none (mid) |
| optimistic | 200 ms | $0.10 | $0.10 | quoted |
| **base (spot/CFD)** | **300 ms** | **$0.20** | **$0.20** | **quoted Dukascopy** |
| stress | 500 ms | $0.30 | $0.25 | quoted × 1.5 |
| harsh | 1000 ms | $0.50 | $0.30 | quoted × 2 |
| **futures_mgc** | **300 ms** | **$0.20** | **$0.20** | **fixed $0.10 (1 tick)** |

P&L is in **USD per troy ounce** per trade. One MGC contract = 10 oz, one GC contract or one CFD lot = 100 oz.

## 4. Research protocol

* **Development data: 2022-01 .. 2025-12.** Walk-forward folds: train 2022-23 → test 2024; train 2022-24 → test 2025. In each fold the parameter set with the highest train t-statistic (≥ 20 trades) is picked and then run on the test year.
* **Untouched holdout: 2026-01 .. 2026-11.** Evaluated once, for the frozen candidate only.
* **Untouched pre-sample: 2015-01 .. 2021-12 CPI/NFP.** Downloaded only after the candidate was frozen; evaluated once.
* Thresholds are in units of the pre-release 1-minute ATR so they adapt as gold went from ~$1,200 (2015) to >$4,000 (2026).
* Every grid stores every trade, so the share of profitable combinations ("census") can be reported, not just the winner.
