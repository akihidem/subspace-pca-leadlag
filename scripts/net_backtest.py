#!/usr/bin/env python
"""Go/no-go for real-money deployment: net-of-cost backtest with data-driven costs.

Estimates Japan-ETF bid-ask spreads (Corwin-Schultz) and liquidity (ADV) from the
cached daily data, then nets them out of the strategy returns. No extra data or
API auth required.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from leadlag.config import DEFAULT, JP_NAMES
from leadlag.data import build_panels
from leadlag.backtest import build_cfull
from leadlag.subspace import PriorModel
from leadlag.strategy import run_backtest
from leadlag.costs import estimate_spreads, adv_jpy, net_returns
from leadlag.metrics import risk_return, annual_return, summarize

OUT = ROOT / "outputs"


def _rr_row(returns, ann):
    return {c: risk_return(returns[c].dropna(), ann) for c in returns.columns}


def main():
    OUT.mkdir(exist_ok=True)
    cfg = DEFAULT
    panels = build_panels(cfg)
    prior = PriorModel.fit(cfg, build_cfull(panels, cfg))
    jp = cfg.jp_tickers

    # --- Estimated per-ETF spread (Corwin-Schultz) and liquidity (ADV) --------
    hs_mean = estimate_spreads(panels, jp)                # one-way, mean of floored C-S
    adv = adv_jpy(panels, jp)

    tbl = pd.DataFrame({
        "sector": [JP_NAMES[t] for t in jp],
        "roundtrip_bps": (hs_mean.reindex(jp) * 2 * 1e4).round(1),
        "half_spread_bps": (hs_mean.reindex(jp) * 1e4).round(1),
        "ADV_oku_yen": (adv.reindex(jp) / 1e8).round(3),
    })
    print("=== Estimated Japan-ETF trading frictions (Corwin-Schultz spread, ADV) ===")
    print(tbl.to_string())
    print(f"\nUniverse median round-trip spread: {(hs_mean.median()*2*1e4):.1f} bps "
          f"| median ADV: {(adv.median()/1e8):.3f} 億円/day "
          f"(~{adv.median()/1e6:.1f}M JPY) -> capacity is tiny")
    tbl.to_csv(OUT / "jp_etf_frictions.csv")

    # --- Net-of-cost backtest at several cost assumptions ---------------------
    # full = cross the whole spread (market-on-open); half = capture mid with
    # limit orders at the open auction (optimistic).
    gross = run_backtest(panels, cfg, prior)
    scenarios = {
        "gross (0 cost)": gross,
        "half spread (limit-ish)": net_returns(panels, cfg, prior, hs_mean * 0.5),
        "full spread (C-S mean)": net_returns(panels, cfg, prior, hs_mean),
        "full + 1bp commission": net_returns(panels, cfg, prior, hs_mean, commission_bps=1.0),
    }
    rr = pd.DataFrame({k: _rr_row(v, cfg.ann_factor) for k, v in scenarios.items()}).T
    ar = pd.DataFrame({k: {c: annual_return(v[c].dropna(), cfg.ann_factor)
                           for c in v.columns} for k, v in scenarios.items()}).T

    print("\n=== R/R by cost scenario ===")
    print(rr.round(2).to_string())
    print("\n=== AR (%/yr) by cost scenario ===")
    print(ar.round(1).to_string())
    rr.round(3).to_csv(OUT / "net_rr_scenarios.csv")

    # --- Verdict --------------------------------------------------------------
    sub_gross = rr.loc["gross (0 cost)", "PCA_SUB"]
    sub_half = rr.loc["half spread (limit-ish)", "PCA_SUB"]
    sub_full = rr.loc["full spread (C-S mean)", "PCA_SUB"]
    print("\n=== VERDICT (PCA_SUB) ===")
    print(f"  gross R/R                      {sub_gross:5.2f}")
    print(f"  net R/R (half spread, limit)   {sub_half:5.2f}")
    print(f"  net R/R (full spread, market)  {sub_full:5.2f}")
    if sub_full > 1.0:
        print("  -> survives full spread; candidate for forward paper trade.")
    elif sub_half > 1.0:
        print("  -> only viable with passive (limit) execution capturing most of the "
              "spread; market-on-open loses money. Fragile.")
    else:
        print("  -> net-negative even with optimistic execution. NOT deployable as-is: "
              "daily full-reform of thin ETFs (median ADV ~4M JPY) is too costly.")


if __name__ == "__main__":
    main()
