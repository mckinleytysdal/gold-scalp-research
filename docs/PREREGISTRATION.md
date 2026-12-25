# Pre-registration: final tests of the frozen rule

Written 2026-12-25, before either final test was run. The commit that adds this
file is the timestamp. Any later change must be listed under "Amendments".

## State of knowledge when this was written

- The rule was chosen on 2022-01 to 2025-12 data after a large search (206,500
  distinct event-rule parameter sets with futures-style costs). Its development
  result is 20 trades, mean +$3.51/oz, t = 3.7. That figure is inflated by
  selection and is not evidence of an edge.
- No saved result of the rule on 2026 or 2015-2021 was found in the project, and
  `src/candidate.py` always saves one when it runs. However, the protocol notes
  in `report/sections_method.md` say each period is "evaluated once", which could
  describe a plan or a past run. The files alone cannot prove that nobody looked.
- When this was written, tick data was missing for 89 of the 168 releases in
  2015-2021, so the older test could not have been run in full.

## The rule (no free parameters)

- Events: US CPI and Employment Situation (NFP) releases, 08:30 New York time.
- Signal: m = mid(T0 + 3 s) - mid(T0 - 1 s). Trade in the direction of m.
- Filter: the direction must equal the sign of the pre-release drift over 15
  minutes, over 60 minutes, and since the first quote of the UTC day.
- Exit: 60 seconds after the entry fill. No stop and no target.
- Costs (`futures_mgc`): 300 ms latency, $0.10 fixed bid-ask spread, $0.20/oz
  slippage per side, $0.20/oz commission per round trip.
- Code: `candidate_trades` in `src/candidate.py` with its default arguments.

## Data

- Primary: every CPI and NFP release in `calendar/presample_events.csv`
  (2015-2021, 168 releases).
- Secondary: every CPI and NFP release from 2026-01 to 2026-11 in
  `calendar/events.csv` (22 releases).
- Excluded: Good Friday releases, because the gold market is closed
  (2015-04-03, 2017-04-14, 2020-04-10, 2021-04-02, 2026-04-03).
- Any other release without usable quotes stops the run. It is not skipped.

## Decision

- **Primary test, which alone decides:** one-sided one-sample t-test on net P&L
  per trade (USD/oz) for 2015-2021. Null hypothesis: the mean is zero or less.
  **Pass** if the mean is above zero and p < 0.05. Otherwise **fail**.
- Fewer than 20 primary trades: the verdict is "inconclusive".
- The 2026 result is descriptive. About 5 trades are expected, which is too few
  to decide anything. It is reported with a confidence interval.
- The pooled result is secondary. Gold rose from about $1,200 to over $4,000, so
  a few recent trades could dominate it.
- Also reported, without affecting the verdict: spot-style costs, stress costs,
  zero costs, P&L in units of pre-release ATR, and results by year and event.

## Commitments

- Each period is run once. Both results are published whatever they show.
- A pass would be evidence under modelled futures costs, not proof of a
  tradable edge. No real order book was available to measure those costs.

## Amendments

- 2026-12-25, before any final test ran: corrected the count of releases with
  missing data from 86 to 89 (87 without Good Fridays). No rule or decision changed.
- 2026-12-25, before any final test ran: excluded the CPI release of 2020-08-12.
  Dukascopy returned an empty file or an error for its release hour on every
  attempt, so the rule cannot be evaluated on it. The owner approved the
  exclusion before any P&L was computed. The primary test covers 163 releases.
