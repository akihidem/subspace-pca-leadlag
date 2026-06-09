"""Low-turnover variants of the lead-lag strategy and a signal-decay diagnostic.

The base strategy reforms a tertile long-short book almost daily (turnover
Σ|Δw| ≈ 2.2/day), which the net-of-cost test shows is eaten by spreads. Here we
ask whether *any* turnover-reduction keeps the edge:

  - rebalance frequency k (hold the book between rebalances),
  - position inertia η: w_t = (1-η) w_{t-1} + η w_target_t,
  - signal EWMA smoothing (halflife h) before forming the book.

For speed, the raw daily PCA_SUB signal is collected in a single walk-forward pass;
all turnover methods are then cheap post-processing (no re-estimation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .strategy import signals_at, ls_weights
from .metrics import risk_return, annual_return


def collect_signals(panels, cfg: Config, prior, strategy: str = "PCA_SUB"):
    """One walk-forward pass. Returns (sig, ocr), both indexed by trade date (t+1),
    columns = Japan tickers. sig = raw cross-sectional signal; ocr = realized
    Open-to-Close return on the trade date. NaN where an asset is unavailable.
    """
    dates, oc, jp, L = panels.dates, panels.oc, cfg.jp_tickers, cfg.L
    sig_rows, oc_rows = {}, {}
    for t in range(L, len(dates) - 1):
        res = signals_at(panels, cfg, prior, t, require_next=True)
        if res is None:
            continue
        d_next = dates[t + 1]
        sig_rows[d_next] = res["signals"][strategy].reindex(jp)
        oc_rows[d_next] = oc.iloc[t + 1].reindex(jp)
    sig = pd.DataFrame(sig_rows).T.sort_index()
    ocr = pd.DataFrame(oc_rows).T.sort_index()
    sig.index.name = ocr.index.name = "Date"
    return sig, ocr


def target_weights(sig: pd.DataFrame, q: float) -> pd.DataFrame:
    """Per-day target long-short weights from a signal panel (eq. 3-6)."""
    cols = sig.columns
    rows = {d: ls_weights(sig.loc[d].dropna(), q).reindex(cols, fill_value=0.0)
            for d in sig.index}
    return pd.DataFrame(rows).T[cols]


def apply_inertia(w_target: pd.DataFrame, eta: float) -> pd.DataFrame:
    """w_t = (1-η) w_{t-1} + η w_target_t  (η=1 -> daily full rebalance)."""
    if eta >= 1.0:
        return w_target
    out = w_target.copy()
    prev = pd.Series(0.0, index=w_target.columns)
    for d in w_target.index:
        prev = (1 - eta) * prev + eta * w_target.loc[d]
        out.loc[d] = prev
    return out


def apply_frequency(w_target: pd.DataFrame, k: int) -> pd.DataFrame:
    """Rebalance to target every k days; hold the book in between (k=1 -> daily)."""
    if k <= 1:
        return w_target
    out = w_target.copy()
    prev = None
    for i, d in enumerate(w_target.index):
        prev = w_target.loc[d] if (i % k == 0 or prev is None) else prev
        out.loc[d] = prev
    return out


def evaluate(weights: pd.DataFrame, ocr: pd.DataFrame, half_spread: pd.Series,
             ann: int = 252) -> dict:
    """Gross/net R/R and turnover for a weight schedule. cost = Σ_j hs_j |Δw_j|."""
    R = (weights * ocr).sum(axis=1)
    dW = weights.diff().abs()
    dW.iloc[0] = weights.iloc[0].abs()                 # initial setup trade
    tov = dW.sum(axis=1)
    cost_full = (dW * half_spread.reindex(weights.columns)).sum(axis=1)
    return {
        "turnover": float(tov.mean()),
        "gross_AR": annual_return(R, ann),
        "gross_RR": risk_return(R, ann),
        "net_half_RR": risk_return(R - 0.5 * cost_full, ann),
        "net_full_RR": risk_return(R - cost_full, ann),
    }


def signal_decay(sig: pd.DataFrame, ocr: pd.DataFrame, q: float, ann: int = 252,
                 horizons=range(0, 6)) -> pd.DataFrame:
    """R/R of the day-t book held against the return h trading days later.

    h=0 is the base (trade next session). If R/R collapses for h>=1, the lead-lag
    is intrinsically a one-day effect and holding longer (lower turnover) earns
    nothing — so it cannot be made low-turnover without losing the edge.
    """
    W = target_weights(sig, q)
    recs = {}
    for h in horizons:
        Rh = (W * ocr.shift(-h)).sum(axis=1).dropna()
        recs[f"h={h}"] = {"RR": risk_return(Rh, ann), "AR": annual_return(Rh, ann)}
    return pd.DataFrame(recs).T
