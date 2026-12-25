# Gold after US CPI and jobs reports: a pre-registered trading test

A tick-level study of whether gold's first move after major US economic releases
can be traded once realistic costs are paid. **It cannot: the rule chosen from
the search failed its final test.**

**Stack:** Python 3.12, NumPy, Numba, pandas, SciPy, PyArrow, uv, Ruff, GitHub Actions

## Result

![Every trade: profitable where the rule was picked, unprofitable on 2015-2021](report/img/verdict.png)

The rule trades in the direction of the first 3 seconds after a release, but only
when that direction agrees with the earlier trend, and exits after 60 seconds.

| Period | Role | Trades | Mean net P&L (USD/oz) | t | 95% interval |
|---|---|---|---|---|---|
| 2022-2025 | Development: rule was picked here | 20 | +3.51 | 3.7 | 1.52 to 5.49 |
| **2015-2021** | **Final test: decides pass or fail** | **42** | **-1.64** | **-3.7** | **-2.53 to -0.74** |
| 2026 | Final test: descriptive only | 3 | -5.17 | -0.3 | -91.50 to 81.16 |

The pass line was a mean above zero with one-sided p < 0.05. The final test gave
p = 0.9997. The rule also lost before costs in 2015-2021 (-0.94 USD/oz), so
cheaper execution would not have rescued it.

The strong development figure came from picking one rule out of a search that
included 206,500 distinct parameter sets on the release events alone. This is what
selection bias looks like: a t-statistic of 3.7 that reverses on new data.

![Distribution of t-statistics across 144,228 parameter sets, with the chosen rule in the far right tail](report/img/search.png)

The full write-up is in the [research report (PDF)](report/gold_release_report.pdf).

![Mean profit under six cost models in both periods](report/img/costs.png)

## Engineering highlights

- **Final tests locked in advance.** The rule, costs and pass line were committed
  before the tests ran ([pre-registration](docs/PREREGISTRATION.md)). The runner
  refuses uncommitted code, incomplete data and a second run.
- **Event-driven tick backtester.** Every order pays latency, spread, slippage and
  commission, and fills at the first quote after it arrives.
- **Checks on luck.** A narrow permutation test passed the rule (p = 0.02). The deflated
  Sharpe ratio, which accounts for a wider search, did not.
- **Independent check.** A second implementation that does not use the backtester
  reproduces all 65 trades in the table exactly.
- **Data problems stop the run.** The coverage check found that 89 of 168 releases
  in the final test period had missing data before any result was computed.

## Architecture

```mermaid
flowchart LR
    A["Dukascopy ticks and Hugging Face mirror"] --> B["data.py: daily tick arrays"]
    C["Release calendar"] --> D["windows.py: ticks around each release"]
    B --> D
    D --> E["rules.py: entry signals"]
    E --> F["engine.py: fills and costs"]
    F --> G["grid_events.py and wf.py: search and walk-forward, 2022-2025"]
    G --> H["Frozen rule and pre-registration"]
    H --> I["final_tests.py: 2015-2021 and 2026, once"]
    I --> J["verify_final.py: independent check"]
```

## Setup and tests

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync --locked
uv run ruff check .
uv run python tests/test_engine.py
uv run python tests/test_final_tests.py
uv run python tests/test_selection.py
```

These need no market data. Tick data is not included in this repository. The
downloaders are `src/download_dukascopy.py` and `src/download_hf.py`. With the data
in place:

```
uv run python src/final_tests.py --check
uv run python src/final_tests.py --dev
```

`--check` reports coverage without computing P&L. `--dev` reproduces the
2022-2025 row. Saved final results are in `results/final_tests.json`.

To rebuild the charts and the PDF from saved results (needs Edge or Chrome). The
burst chart is skipped if its large data file is absent:

```
uv run python src/charts.py
uv run python src/make_report.py
```

## How to read this repo

1. [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md): the exact question, rule and pass line
2. [src/engine.py](src/engine.py): how a simulated order is filled and charged
3. [src/rules.py](src/rules.py): the entry rules that were searched
4. [src/final_tests.py](src/final_tests.py): the guarded final test

[STUDY.md](STUDY.md) walks through the code and the statistics. Notes on the wider search and what else failed are in
[report/sections_search.md](report/sections_search.md).

## Limits

- Futures costs are modelled. No free history of the COMEX order book was available
  to measure them. Prices come from a spot feed.
- The older notes say each period is "evaluated once" without saying whether that
  had already happened. No earlier result was found, but a past look cannot be
  ruled out.
- One release (2020-08-12) was excluded before the test because the source had no
  data for it. Five Good Friday releases were excluded because the market is closed.
- Three trades in 2026 are too few to support any conclusion.
- The code was written with AI assistance (Claude).
- This is research, not trading advice.

## Data

- Dukascopy historical XAUUSD ticks.
- [CarlosSilva1/xauusd-ticks](https://huggingface.co/datasets/CarlosSilva1/xauusd-ticks)
  on Hugging Face (CC-BY-4.0), which matched our own Dukascopy files on 293 overlapping hours.
- Release dates from the BLS, BEA and Federal Reserve.
