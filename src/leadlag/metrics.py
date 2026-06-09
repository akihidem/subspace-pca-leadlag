"""Performance metrics (§4.2): AR, RISK, R/R, MDD."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annual_return(r: pd.Series, ann: int = 252) -> float:
    """AR = ann * mean(daily return), in percent (eq. 27, daily annualization)."""
    return float(ann * r.mean() * 100.0)


def annual_risk(r: pd.Series, ann: int = 252) -> float:
    """RISK = sqrt(ann) * std(daily return, ddof=1), in percent (eq. 28)."""
    return float(np.sqrt(ann) * r.std(ddof=1) * 100.0)


def risk_return(r: pd.Series, ann: int = 252) -> float:
    """R/R = AR / RISK (eq. 29)."""
    risk = annual_risk(r, ann)
    return float(annual_return(r, ann) / risk) if risk > 0 else np.nan


def max_drawdown(r: pd.Series) -> float:
    """MDD as a positive percent magnitude of the worst peak-to-trough (eq. 30).

    The paper defines MDD ≤ 0; tables report its magnitude, so we return |MDD| %.
    """
    wealth = (1.0 + r).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(-dd.min() * 100.0)


def apply_costs(returns: pd.DataFrame, turnover: pd.DataFrame, bps: float) -> pd.DataFrame:
    """Net returns after proportional transaction costs.

    cost_t = (bps/1e4) * turnover_t, where turnover_t = Σ_j |Δw_{j,t}| is the gross
    traded weight (both legs). ``bps`` is charged per unit of traded weight (so a
    full reform of the |w|=2 book costs ~ 4*bps/1e4 on a fully-flipped day).
    """
    cost = (bps / 1e4) * turnover.reindex_like(returns).fillna(0.0)
    return returns - cost


def cost_sweep(returns: pd.DataFrame, turnover: pd.DataFrame,
               bps_levels=(0, 1, 2, 5, 10), ann: int = 252) -> pd.DataFrame:
    """R/R of each strategy across a grid of per-unit-traded-weight cost levels."""
    recs = {}
    for bps in bps_levels:
        net = apply_costs(returns, turnover, bps)
        recs[f"{bps}bps"] = {c: risk_return(net[c].dropna(), ann) for c in net.columns}
    return pd.DataFrame(recs).T


def summarize(returns: pd.DataFrame, ann: int = 252) -> pd.DataFrame:
    """Table 2 style summary: AR, RISK, R/R, MDD per strategy."""
    recs = {}
    for col in returns.columns:
        r = returns[col].dropna()
        recs[col] = {
            "AR": annual_return(r, ann),
            "RISK": annual_risk(r, ann),
            "R/R": risk_return(r, ann),
            "MDD": max_drawdown(r),
        }
    return pd.DataFrame(recs).T[["AR", "RISK", "R/R", "MDD"]]
