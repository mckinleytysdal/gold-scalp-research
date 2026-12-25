# Study guide

What to understand before you talk about this project. Work through it with the code
open. The self-test at the end has short answers.

## The story in 30 seconds

"I tested whether gold's first move after US inflation and jobs reports can be traded.
After searching about 206,500 parameter sets I had a rule that made $3.51 an ounce on
20 trades, with a t-statistic of 3.7. Before trusting it, I locked the rule and the pass
line in a commit and tested it once on 2015-2021. It lost $1.64 an ounce on 42 trades.
The result was a clean failure, and the process caught it."

If asked who wrote the code: it was written with AI assistance. Say so, then show that
you can explain it.

## The core ideas

### 1. Bid, ask, spread and slippage
You buy at the ask (higher) and sell at the bid (lower), so a trade starts out losing
the spread. **Slippage** is the extra you lose because the price moves while your order
travels. **Commission** is the broker's fee.

Primary cost per round trip: 0.10 spread + 2 × 0.20 slippage + 0.20 commission =
**$0.70 per ounce**. One micro gold contract is 10 ounces, so that is $7 per trade.

### 2. Look-ahead bias
Using information you would not have had at the time. The code avoids it with **as-of
lookups**: `mid_at(t, bid, ask, x)` returns the last quote at or before time `x`.

### 3. The t-statistic
`t = mean / (standard deviation / √n)`. It measures how many standard errors the average
is away from zero.

Check the final test by hand: 2.872 / √42 = 0.443, and -1.640 / 0.443 = **-3.70**.

### 4. The p-value
The probability of a result at least this good if the true average were zero. The test is
one-sided because only a profit would count as a pass. Here p = 0.9997, which means the
result sits far on the losing side.

### 5. Selection bias
Test enough worthless rules and the best one looks good. At a 5% threshold, 1 in 20
worthless rules passes by luck. A t of 3.7 is impressive for one planned test. It is much
less impressive for the best of thousands.

### 6. In-sample, walk-forward and holdout
- **In-sample (development):** the data used to pick the rule, 2022-2025.
- **Walk-forward:** pick on earlier years, trade the next year, then roll forward.
- **Holdout:** data nobody uses until the end, here 2015-2021 and 2026.

### 7. Permutation test
Shuffle the thing you believe matters, here the pre-release trend signs, and see how good
the best result gets by chance. Repeat 2,000 times. The p-value is the share of shuffles
that match or beat the real result: 0.02 here. It covered only 1,050 related sets, not the
whole search, and that is why it was too kind.

### 8. Deflated Sharpe ratio
The Sharpe ratio per trade is mean / standard deviation: 3.506 / 4.242 = **0.83**. The
deflated version asks how likely it is that this beats the best of N worthless rules. The
answers are 0.80 for N = 10, 0.22 for N = 100 and 0.02 for N = 1,000. The usual bar is 0.95.

## Code walkthrough

Read the files in this order.

**`src/engine.py`: the backtester**
- `Costs` holds one cost model. `COST_SCENARIOS` lists the six used.
- `exec_trade` simulates one trade. It finds the first quote at or after signal time plus
  latency, computes the entry price, steps through ticks checking the stop and target, then
  exits with latency again.
- `d` is +1 for long and -1 for short. `m + d * (hs + slip)` makes a buyer pay more and a
  seller receive less, with one formula for both.
- `@njit` compiles the function to machine code with Numba. Looping over ticks in plain
  Python would be far slower.

**`src/rules.py`: entry rules**
- `signal_A` measures the first move. `signal_B` waits for a range to break. `signal_C`
  looks for a fast burst.
- Thresholds are in units of ATR, the average 1-minute high-low range in the hour before
  the release, so they adapt as gold becomes more or less volatile.

**`src/candidate.py`: the frozen rule**
- Runs `signal_A` with a 3-second window and no threshold, then keeps only trades where
  `a15`, `a60` and `aday` are all positive. That means the first move agrees with all three
  earlier trends.

**`src/wf.py`: walk-forward**
- `FOLDS` holds the train and test years. `walk_forward` picks the highest train t-statistic
  among sets with at least 20 trades, then scores that set on the test year.

**`src/final_tests.py`: the guarded final test**
- `load_windows` lists every release that lacks usable data.
- `summarise` computes n, mean, t, p and the 95% interval. `verdict` applies the pass line.
- `main` refuses to run with uncommitted code, missing data or an existing result.

**`src/verify_final.py`: the second opinion**
- Rebuilds the rule without `engine.py`. If both versions agree on every trade, a coding
  slip in one of them is unlikely. An idea that is wrong in both would not be caught.

## Questions to expect

**Why does a losing strategy belong on your resume?**
It shows I can tell a real result from a lucky one. The test was fixed in advance and I
published what it said.

**Why is testing on older data valid?**
The rule was picked without it, so it is still unseen data. The weakness is that markets
change, so older years may not represent today.

**Why did 2015-2021 decide and not 2026?**
2026 gave only 3 trades. Their 95% interval runs from about -$91 to +$81 an ounce, so they
cannot support any conclusion.

**Could the rule work only when inflation is high?**
Possibly. This data cannot separate that from luck. It would be a new hypothesis and would
need new data to test.

**It lost money with t = -3.7. Why not trade the opposite?**
That would be a new rule chosen after seeing the answer, which is the mistake the project
is designed to avoid. Reversing also does not reverse the costs. Before costs the rule lost
$0.94 an ounce, and $0.70 of costs would leave about $0.24.

**Nearby settings also worked in development. Isn't that evidence?**
Less than it looks. The 2, 5 and 10 second versions traded the same 20 releases plus at most
one more, so they shared the same luck.

**How do you know the backtester is right?**
Unit tests on artificial prices with known answers, plus a second implementation that matches
all 65 trades. Neither proves that the cost assumptions match a real broker.

**What is the biggest weakness?**
Futures costs are modelled, not measured, and the prices come from a spot feed. Also, older
notes do not make clear whether anyone had already looked at the final test periods.

**What would you do differently?**
Lock the final test before starting the search, count every rule tried from the beginning,
and check data coverage first. Half the final test data was missing and the older code would
have skipped it silently.

## Self-test

1. What does a round trip cost on one micro contract under the primary model?
2. Why does the engine fill at the first quote *after* the latency and not the last one before?
3. n = 25, mean = 1, standard deviation = 5. What is t?
4. You test 200 worthless rules at p < 0.05. How many pass on average?
5. Why did the permutation test pass when the deflated Sharpe ratio did not?

<details><summary>Answers</summary>

1. $0.70 × 10 ounces = $7.
2. The order does not reach the market until then. An earlier quote is a price you could no
   longer trade at.
3. 1 / (5 / √25) = 1.
4. About 10.
5. The permutation test covered 1,050 related sets. The deflated Sharpe ratio was scaled for a
   wider search, including the families that were discarded.

</details>
