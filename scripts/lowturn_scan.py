#!/usr/bin/env python
"""Does a low-turnover version keep the edge? Signal-decay + turnover-method sweep.

One walk-forward pass collects the raw PCA_SUB signal; then we (1) measure how fast
the predictive content decays with holding horizon, and (2) sweep turnover-reduction
methods (rebalance frequency, position inertia, signal EWMA), reporting net-of-cost
R/R at the estimated Japan-ETF spreads.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from leadlag.config import DEFAULT
from leadlag.data import build_panels
from leadlag.backtest import build_cfull
from leadlag.subspace import PriorModel
from leadlag.costs import estimate_spreads
from leadlag.lowturn import (collect_signals, target_weights, apply_inertia,
                             apply_frequency, evaluate, signal_decay)

OUT = ROOT / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    cfg = DEFAULT
    panels = build_panels(cfg)
    prior = PriorModel.fit(cfg, build_cfull(panels, cfg))
    hs = estimate_spreads(panels, cfg.jp_tickers)         # one-way C-S half-spread
    ann = cfg.ann_factor

    sig, ocr = collect_signals(panels, cfg, prior, "PCA_SUB")
    print(f"Collected PCA_SUB signals: {sig.shape[0]} trade days\n")

    # --- (1) signal decay: how far ahead does the US shock predict? -----------
    decay = signal_decay(sig, ocr, cfg.q, ann)
    print("=== Signal decay: R/R of the day-t book held h days later ===")
    print(decay.round(2).to_string())
    decay.round(3).to_csv(OUT / "lowturn_decay.csv")

    # --- (2) turnover-reduction sweep -----------------------------------------
    w_target = target_weights(sig, cfg.q)
    rows = {}
    rows["daily (base)"] = evaluate(w_target, ocr, hs, ann)
    for k in (2, 3, 5, 10, 20):
        rows[f"rebal every {k}d"] = evaluate(apply_frequency(w_target, k), ocr, hs, ann)
    for eta in (0.5, 0.3, 0.2, 0.1, 0.05):
        rows[f"inertia eta={eta}"] = evaluate(apply_inertia(w_target, eta), ocr, hs, ann)
    for h in (2, 3, 5, 10):
        w_s = target_weights(sig.ewm(halflife=h).mean(), cfg.q)
        rows[f"EWMA halflife={h}"] = evaluate(w_s, ocr, hs, ann)

    tbl = pd.DataFrame(rows).T[["turnover", "gross_RR", "net_half_RR", "net_full_RR", "gross_AR"]]
    print("\n=== Turnover-reduction sweep (PCA_SUB, net at estimated C-S spread) ===")
    print(tbl.round(2).to_string())
    tbl.round(3).to_csv(OUT / "lowturn_sweep.csv")

    # --- verdict --------------------------------------------------------------
    best_full = tbl["net_full_RR"].max()
    best_full_cfg = tbl["net_full_RR"].idxmax()
    best_half = tbl["net_half_RR"].max()
    best_half_cfg = tbl["net_half_RR"].idxmax()
    print("\n=== VERDICT (low-turnover) ===")
    print(f"  best net R/R (full spread): {best_full:5.2f}  @ {best_full_cfg}")
    print(f"  best net R/R (half spread): {best_half:5.2f}  @ {best_half_cfg}")
    d1 = decay.loc['h=1', 'RR'] if 'h=1' in decay.index else float('nan')
    print(f"  signal R/R at h=0: {decay.loc['h=0','RR']:.2f}  -> h=1: {d1:.2f}")
    if best_full > 1.0:
        print("  -> a low-turnover config survives full spread. Worth forward paper trade.")
    elif best_half > 1.0:
        print("  -> survives only with passive execution. Fragile but possible.")
    else:
        print("  -> no turnover-reduction recovers a tradable net edge. The lead-lag is "
              "intrinsically one-day; holding longer just decays it. Confirms the signal "
              "is research-grade, not deployable in these instruments.")


if __name__ == "__main__":
    main()
