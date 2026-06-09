"""Data-driven transaction-cost estimation and net-of-cost backtest.

Since J-Quants/yfinance give no historical bid-ask quotes on standard tiers, we
estimate the proportional bid-ask spread from daily High/Low with the
**Corwin-Schultz (2012)** estimator, and report **Amihud (2002)** dollar volume
(ADV) as a capacity diagnostic. The estimated half-spread is charged per unit of
traded weight in a net-of-cost walk-forward.

Caveat: Corwin-Schultz estimates the *average intraday* proportional spread from
daily ranges; the strategy executes at the open auction (寄り付き), whose effective
spread can differ. Treat the net result as an informed estimate, not a guarantee —
the decisive confirmation is a live/forward paper trade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .strategy import STRATEGIES, signals_at

_DEN = 3.0 - 2.0 * np.sqrt(2.0)


def corwin_schultz_spread(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Per-asset proportional bid-ask spread S_t (decimal) from daily High/Low.

    Uses consecutive day pairs (t, t+1); negative estimates are floored to 0
    (Corwin-Schultz recommend setting negative two-day spreads to zero).
    """
    high = high.where(high > 0)                  # guard non-positive / missing prints
    low = low.where(low > 0)
    h, l = np.log(high), np.log(low)
    rng2 = (h - l) ** 2                          # single-day squared log-range
    beta = rng2 + rng2.shift(-1)                 # β_t = r_t^2 + r_{t+1}^2
    hi2 = np.maximum(high, high.shift(-1))
    lo2 = np.minimum(low, low.shift(-1))
    gamma = (np.log(hi2 / lo2)) ** 2             # γ_t over the 2-day window
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _DEN - np.sqrt(gamma / _DEN)
    S = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return S.clip(lower=0.0)


def estimate_spreads(panels, tickers, *, quantile: float | None = None) -> pd.Series:
    """Per-asset one-way cost = half of the period spread.

    Aggregates the daily Corwin-Schultz estimates by the **mean** of the
    floored-at-zero series (the estimator's recommended aggregate; the median is
    near-zero because >50% of daily two-day estimates floor to zero). Passing a
    ``quantile`` returns that quantile instead (e.g. 0.75 for a stress case).
    """
    S = corwin_schultz_spread(panels.high_px[tickers], panels.low_px[tickers])
    agg = S.mean() if quantile is None else S.quantile(quantile)
    return (agg / 2.0).rename("half_spread")     # one-way crossing cost


def adv_jpy(panels, tickers) -> pd.Series:
    """Average daily traded value (JPY) = mean(Close * Volume) per asset."""
    dv = panels.close_px[tickers] * panels.volume[tickers]
    return dv.mean().rename("ADV_JPY")


def net_returns(panels, cfg: Config, prior, half_spread: pd.Series,
                commission_bps: float = 0.0) -> pd.DataFrame:
    """Walk-forward net-of-cost returns. cost_t = Σ_j (half_spread_j + comm) |Δw_j|.

    half_spread is a per-asset one-way proportional cost (decimal); commission_bps
    is an additional flat per-side cost in basis points.
    """
    oc, dates, jp, L = panels.oc, panels.dates, cfg.jp_tickers, cfg.L
    comm = commission_bps / 1e4
    per_unit = (half_spread.reindex(jp).fillna(half_spread.median()) + comm)

    zero = pd.Series(0.0, index=jp)
    prev_w = {s: zero for s in STRATEGIES}
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for t in range(L, len(dates) - 1):
        res = signals_at(panels, cfg, prior, t, require_next=True)
        if res is None:
            continue
        d_next = dates[t + 1]
        oc_next = oc.iloc[t + 1]
        jp_avail = res["jp_avail"]
        rrow = {}
        for s, w in res["weights"].items():
            gross = float((w * oc_next[jp_avail]).sum())
            w_full = w.reindex(jp, fill_value=0.0)
            dw = (w_full - prev_w[s]).abs()
            cost = float((per_unit * dw).sum())
            rrow[s] = gross - cost
            prev_w[s] = w_full
        rows[d_next] = rrow
    out = pd.DataFrame.from_dict(rows, orient="index").sort_index()[STRATEGIES]
    out.index.name = "Date"
    return out
