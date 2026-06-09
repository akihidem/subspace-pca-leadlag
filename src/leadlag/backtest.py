"""High-level driver: build data, fit prior, run strategies, summarize (§4)."""

from __future__ import annotations

import pandas as pd

from .config import Config, DEFAULT
from .data import build_panels, Panels
from .subspace import PriorModel
from .strategy import run_backtest
from .metrics import summarize


def build_cfull(panels: Panels, cfg: Config) -> pd.DataFrame:
    """C_full = correlation of close-to-close returns over the 2010-2014 window (§4.3).

    Restricted to assets that actually traded in that window (XLC/XLRE excluded).
    Correlation is invariant to the per-asset standardization in eq. (8)-(9).
    """
    cc = panels.cc.loc[cfg.cfull_start:cfg.cfull_end]
    avail = [c for c in cc.columns if cc[c].notna().sum() > cfg.L]
    return cc[avail].corr()


def run(cfg: Config = DEFAULT, *, force: bool = False):
    """Run the full reproduction.

    Returns (returns_df, turnover_df, summary_df, panels, prior).
    """
    panels = build_panels(cfg, force=force)
    cfull = build_cfull(panels, cfg)
    prior = PriorModel.fit(cfg, cfull)
    returns, turnover = run_backtest(panels, cfg, prior, return_turnover=True)
    summary = summarize(returns, ann=cfg.ann_factor)
    return returns, turnover, summary, panels, prior
