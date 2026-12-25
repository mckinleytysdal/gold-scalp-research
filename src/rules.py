"""Entry rules. Each simulate_* function turns tick windows + parameters into trades.

Windows come from windows.py (dicts with t, bid, ask, T0, atr, px, label, date).
All thresholds are in units of the pre-anchor 1-minute ATR (`atr`, mean
high-low of 1-min mid bars over T0-60min .. T0-1min), so they adapt to the
volatility regime (gold went from ~$1,800 to >$4,000 over the sample).

Rule A  "impulse":   look w seconds after T0. Initial move m = mid(T0+w) - mid(T0-1s).
                     If |m| >= k*ATR, trade in the direction of m.
Rule B  "breakout":  record mid high/low over [T0-1s, T0+R]. Enter on the first
                     break beyond high + b*ATR / low - b*ATR within the next `wait`
                     seconds, in the break direction.
Rule C  "momentum burst": in [T0+a, T0+b], enter on the first tick where the
                     N-second mid change is >= k*ATR, in its direction.
Exits for all: time stop H seconds, optional stop sl*ATR, optional target tp*ATR.
"""
import numpy as np

from engine import exec_trade, mid_at, range_between, first_breakout, first_impulse


def _exec(w, t_sig, d, H, sl, tp, c):
    atr = w["atr"]
    return exec_trade(w["t"], w["bid"], w["ask"], np.int64(t_sig), d, np.int64(H * 1000),
                      sl * atr, tp * atr, c.latency_ms, c.slip, c.comm, c.spread_mult, c.tp_through, c.fixed_spread)


def signal_A(w, ws, k):
    if not np.isfinite(w["atr"]) or w["atr"] <= 0:
        return None
    t_sig = w["T0"] + int(ws * 1000)
    m = mid_at(w["t"], w["bid"], w["ask"], t_sig) - w["px"]
    if not np.isfinite(m) or abs(m) < k * w["atr"] or m == 0:
        return None
    return t_sig, int(np.sign(m)), m


def signal_B(w, R, b, wait):
    if not np.isfinite(w["atr"]) or w["atr"] <= 0:
        return None
    T0 = w["T0"]
    hi, lo = range_between(w["t"], w["bid"], w["ask"], T0 - 1000, T0 + int(R * 1000))
    if hi < -1e17:
        return None
    tt, d = first_breakout(w["t"], w["bid"], w["ask"], T0 + int(R * 1000), T0 + int((R + wait) * 1000),
                           hi + b * w["atr"], lo - b * w["atr"])
    if d == 0:
        return None
    return int(tt), int(d), hi - lo


def signal_C(w, a, b, N, k):
    if not np.isfinite(w["atr"]) or w["atr"] <= 0:
        return None
    T0 = w["T0"]
    tt, d, mv = first_impulse(w["t"], w["bid"], w["ask"], T0 + int(a * 1000), T0 + int(b * 1000),
                              int(N * 1000), k * w["atr"])
    if d == 0:
        return None
    return int(tt), int(d), mv


def run(ws, signal_fn, sig_params, H, sl, tp, costs, fade=False):
    """Return list of trade dicts for one parameter set."""
    out = []
    for w in ws:
        s = signal_fn(w, *sig_params)
        if s is None:
            continue
        t_sig, d, m = s
        if fade:
            d = -d
        pnl, e, x, te, tx, kind = _exec(w, t_sig, d, H, sl, tp, costs)
        if not np.isfinite(pnl):
            continue
        out.append({"date": w["date"], "label": w["label"], "T0": w["T0"], "t_sig": t_sig, "dir": d,
                    "m": m, "atr": w["atr"], "entry": e, "exit": x, "t_entry": te, "t_exit": tx,
                    "kind": kind, "pnl": pnl, "pnl_atr": pnl / w["atr"]})
    return out
