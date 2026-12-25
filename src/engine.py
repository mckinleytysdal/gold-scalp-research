"""Tick-level execution simulator for short-hold gold trades.

All prices are USD per troy ounce. P&L is reported per 1 oz
(1 MGC micro contract = 10 oz, 1 GC contract = 100 oz, 1 CFD lot = 100 oz).

Execution model (applies to every order):
  * An order decided at time t_dec reaches the market at t_dec + latency_ms.
    It fills at the first quote with timestamp >= that time (stale quotes and
    gaps during fast markets are therefore paid for, not skipped).
  * Market buys pay ask, market sells receive bid. The quoted half-spread can be
    multiplied (spread_mult) to model a wider retail/CFD book.
  * Every market fill pays an extra `slip` USD/oz on top (1 MGC tick = 0.10).
  * Commission `comm` USD/oz per round trip is subtracted from every trade.
  * Stop-loss: monitored on the executable side (bid for longs, ask for
    shorts). When breached at tick k, a market exit is sent at t[k] (with latency
    and slippage like any other market order).
  * Take-profit: resting limit order. Fills at the limit price only when the
    executable side trades THROUGH it by `tp_through` (conservative: no fills on
    a mere touch).
  * Time stop: market exit decided at entry_fill_time + hold.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Costs:
    latency_ms: int = 300
    slip: float = 0.20        # USD/oz per market fill (2 MGC ticks)
    comm: float = 0.20        # USD/oz round trip (~$2/MGC RT incl. exchange fees)
    spread_mult: float = 1.0
    tp_through: float = 0.10
    fixed_spread: float = 0.0  # >0: ignore quoted spread, pay this fixed bid-ask (futures-style model)

    def label(self):
        return f"lat{self.latency_ms}ms slip{self.slip:.2f} comm{self.comm:.2f} spr x{self.spread_mult:g}"


COST_SCENARIOS = {
    "zero": Costs(300, 0.0, 0.0, 0.0, 0.0),         # mid-to-mid, no friction, realistic 300 ms timing (diagnostic only)
    "optimistic": Costs(200, 0.10, 0.10, 1.0, 0.05),
    "base": Costs(300, 0.20, 0.20, 1.0, 0.10),
    "stress": Costs(500, 0.30, 0.25, 1.5, 0.20),
    "harsh": Costs(1000, 0.50, 0.30, 2.0, 0.30),
    # COMEX micro gold style: 1-tick book ($0.10) + 2 ticks slippage per side at news,
    # ~$2.0 per MGC round trip all-in. Not verifiable with free data (no futures book history).
    "futures_mgc": Costs(300, 0.20, 0.20, 1.0, 0.10, 0.10),
}


@njit(cache=True)
def _first_at_or_after(t, x, lo):
    # binary search in t[lo:] for first index with t >= x
    hi = len(t)
    while lo < hi:
        mid = (lo + hi) // 2
        if t[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def exec_trade(t, bid, ask, t_sig, d, hold_ms, sl, tp,
               latency_ms, slip, comm, spread_mult, tp_through, fixed_spread=0.0):
    """Simulate one trade. d=+1 long, -1 short. sl/tp in USD/oz (<=0 disables).
    Returns (pnl, entry_px, exit_px, t_entry, t_exit, exit_kind)
    exit_kind: 0 time, 1 stop, 2 target, -1 no fill."""
    n = len(t)
    j = _first_at_or_after(t, t_sig + latency_ms, 0)
    if j >= n:
        return np.nan, np.nan, np.nan, -1, -1, -1
    m = 0.5 * (bid[j] + ask[j])
    hs = 0.5 * (ask[j] - bid[j]) * spread_mult if fixed_spread <= 0 else 0.5 * fixed_spread
    entry = m + d * (hs + slip)
    t_entry = t[j]
    t_end = t_entry + hold_ms
    t_dec = t_end
    kind = 0
    k = j + 1
    while k < n and t[k] < t_end:
        mk = 0.5 * (bid[k] + ask[k])
        hk = 0.5 * (ask[k] - bid[k]) * spread_mult if fixed_spread <= 0 else 0.5 * fixed_spread
        exe = mk - d * hk
        move = d * (exe - entry)
        if sl > 0 and move <= -sl:
            t_dec = t[k]
            kind = 1
            break
        if tp > 0 and move >= tp + tp_through:
            exit_px = entry + d * tp
            pnl = d * (exit_px - entry) - comm
            return pnl, entry, exit_px, t_entry, t[k], 2
        k += 1
    x = _first_at_or_after(t, t_dec + latency_ms, j)
    if x >= n:
        x = n - 1
    mx = 0.5 * (bid[x] + ask[x])
    hx = 0.5 * (ask[x] - bid[x]) * spread_mult if fixed_spread <= 0 else 0.5 * fixed_spread
    exit_px = mx - d * (hx + slip)
    pnl = d * (exit_px - entry) - comm
    return pnl, entry, exit_px, t_entry, t[x], kind


@njit(cache=True)
def mid_at(t, bid, ask, x):
    """mid of the last quote with timestamp <= x (as-of lookup)."""
    i = _first_at_or_after(t, x + 1, 0) - 1
    if i < 0:
        return np.nan
    return 0.5 * (bid[i] + ask[i])


@njit(cache=True)
def range_between(t, bid, ask, a, b):
    """(high, low) of mid over quotes with a <= t < b, plus as-of quote at a."""
    i = _first_at_or_after(t, a + 1, 0) - 1
    if i < 0:
        i = 0
    hi = -1e18
    lo = 1e18
    while i < len(t) and t[i] < b:
        m = 0.5 * (bid[i] + ask[i])
        if m > hi:
            hi = m
        if m < lo:
            lo = m
        i += 1
    return hi, lo


@njit(cache=True)
def first_breakout(t, bid, ask, a, b, up, dn):
    """First tick in [a, b) where mid > up (ret +1) or mid < dn (ret -1).
    Returns (time, direction); (-1, 0) if none."""
    i = _first_at_or_after(t, a, 0)
    while i < len(t) and t[i] < b:
        m = 0.5 * (bid[i] + ask[i])
        if m > up:
            return t[i], 1
        if m < dn:
            return t[i], -1
        i += 1
    return -1, 0


@njit(cache=True)
def first_impulse(t, bid, ask, a, b, lookback_ms, thresh):
    """First tick in [a, b) where |mid(t) - mid(t - lookback)| >= thresh.
    Returns (time, direction, move)."""
    i = _first_at_or_after(t, a, 0)
    while i < len(t) and t[i] < b:
        m = 0.5 * (bid[i] + ask[i])
        p = mid_at(t, bid, ask, t[i] - lookback_ms)
        if not np.isnan(p):
            mv = m - p
            if mv >= thresh:
                return t[i], 1, mv
            if -mv >= thresh:
                return t[i], -1, mv
        i += 1
    return -1, 0, 0.0


@njit(cache=True)
def atr_1m(t, bid, ask, a, b):
    """Mean high-low range of 1-minute mid bars over [a, b)."""
    nb = (b - a) // 60000
    tot = 0.0
    cnt = 0
    for q in range(nb):
        hi, lo = range_between(t, bid, ask, a + q * 60000, a + (q + 1) * 60000)
        if hi > -1e17 and hi >= lo:
            tot += hi - lo
            cnt += 1
    if cnt == 0:
        return np.nan
    return tot / cnt


def stats(pnl, dates=None, risk_unit=None, years=None):
    """Summary statistics for a vector of per-trade P&L (USD/oz)."""
    pnl = np.asarray(pnl, dtype=float)
    pnl = pnl[~np.isnan(pnl)]
    n = len(pnl)
    if n == 0:
        return {"n": 0}
    eq = np.cumsum(pnl)
    dd = np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq) if n else 0.0
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf
    sd = pnl.std(ddof=1) if n > 1 else np.nan
    out = {
        "n": n,
        "win%": 100 * len(wins) / n,
        "avg$": pnl.mean(),
        "med$": float(np.median(pnl)),
        "tot$": pnl.sum(),
        "PF": pf,
        "maxDD$": dd,
        "t": pnl.mean() / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan,
    }
    if years:
        tpy = n / years
        out["trades/yr"] = tpy
        out["Sharpe(ann)"] = pnl.mean() / sd * np.sqrt(tpy) if sd and sd > 0 else np.nan
    if risk_unit is not None:
        r = pnl / np.asarray(risk_unit, dtype=float)[: len(pnl)]
        out["avgR"] = np.nanmean(r)
    return out
