## 5. What was searched, and what failed

> Written before the final test. The rule that came out of this search later failed on 2015-2021 data, so read any
> "edge" mentioned below as a development result only. See the [README](../README.md).

Everything below is **after costs**, P&L in USD per ounce, development data 2022-2025 unless stated.

### 5.1 Release-minute rules on CPI, NFP, FOMC, PCE, GDP (185 releases)

| Rule family | Combos | % combos > 0 (2022-23) | % combos > 0 (2024-25) | Walk-forward OOS (picked on train) |
|---|---|---|---|---|
| A: first N-second move > k·ATR, trade its direction | 34,272 | 0.4% | 0.1% | 13 trades, −$1.14/oz, PF 0.35 |
| B: break of the first-R-seconds range | 12,656 | 0.3% | 0.2% | 22 trades, −$1.59/oz, PF 0.46 |
| C: first N-second burst > k·ATR within a window | 9,044 | 3.3% | 2.8% | 23 trades, −$3.29/oz, PF 0.31 |
| AT: rule A + pre-release trend filter | 30,464 | 1.1% | 0.2% | 22 trades, +$0.68/oz, PF 1.31, t 0.5 |

(base spot/CFD costs). The same grids with futures-style costs: A 4.5% / 10.5% of combos positive, C 15.7% / 18.8%, AT 7.0% / 17.6%; walk-forward OOS AT 24 trades +$1.54/oz (PF 2.0, t 1.3), C 42 trades +$0.67/oz (PF 1.2, t 0.5), B negative.

**Frictionless check** (mid prices, 300 ms timing): the average continuation of the first post-release move over the next 10-120 s is between −$0.7 and +$0.7 per oz for every look-back from 1 s to 60 s, i.e. indistinguishable from zero, while the quoted round-trip spread right after the release is $0.6-1.5. Plain "the first move continues" is not there to harvest.

### 5.2 Every weekday 08:30 and 10:00 New York (2,126 anchors: claims, PPI, retail sales, ISM, JOLTS ...)

Rules A, C, AT: **0.0%** of ~100,000 combos positive in both halves after base costs. Smaller releases do not help.

### 5.3 Session opens (London 08:00, COMEX 08:20 NY, NYSE 09:30 NY), incl. big-Asian-range and Monday-gap days

Rules A, C, AT: 0.0-0.1% of ~76,000 combos positive after base costs; walk-forward OOS −$0.3 to −$1.4/oz.

### 5.4 Momentum bursts at any time of day (897,386 bursts, 1-second grid)

After a burst (10-second move ≥ k × local σ) the next 10-120 s **mean-revert slightly** (−$0.00 to −$0.12/oz before costs), at every hour of the day, every year, every burst size, and regardless of the 15-min / 1-h / day trend, tick-rate spike, Asian-range expansion or prior-day range. Round-trip spread is ~$0.43. There is no intraday short-horizon momentum in gold to scalp. The single exception: bursts **in the first ~5 s after a top-tier release** that agree with the pre-release drift.

![bursts](img/bursts_continuation.png)

### 5.5 Prop-firm-compatible variants (blackout windows)

| Variant | Result |
|---|---|
| Same signal, entry after the blackout (T0+125 s .. +605 s), hold 10-120 s | negative everywhere: −$0.3 to −$1.0/oz futures costs, worse spot |
| Open before the blackout in the drift direction (or against it), close after it (T0−130..−630 s → T0+125..+605 s) | 576 cells, best t = 1.2, worst t = −2.7: noise plus costs |

So whatever edge exists lives in the first seconds after CPI/NFP. Nothing survives once you wait out a 2-minute blackout.
