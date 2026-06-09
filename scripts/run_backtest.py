#!/usr/bin/env python
"""Reproduce the paper's empirical analysis (Tables 2-4, Figure 2).

Usage:
    python scripts/run_backtest.py            # use cached data
    python scripts/run_backtest.py --force    # re-download prices
    python scripts/run_backtest.py --no-factors
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from leadlag.config import DEFAULT
from leadlag.backtest import run
from leadlag.metrics import summarize, cost_sweep

OUT = ROOT / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download prices")
    ap.add_argument("--no-factors", action="store_true", help="skip FF3/Carhart regressions")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    cfg = DEFAULT

    returns, turnover, summary, panels, prior = run(cfg, force=args.force)
    returns.to_csv(OUT / "strategy_returns.csv")
    turnover.to_csv(OUT / "strategy_turnover.csv")

    print(f"\nCommon trading days: {len(panels.dates)}  "
          f"({panels.dates.min().date()} .. {panels.dates.max().date()})")
    print(f"Backtest observations per strategy: {returns['PCA_SUB'].notna().sum()}\n")

    print("=== Table 2: Summary statistics (AR/RISK in %, annualized x252) ===")
    print(summary.round(2).to_string())
    summary.round(2).to_csv(OUT / "table2_summary.csv")

    # --- Out-of-sample slice: evaluate after the C_full calibration window ----
    oos_start = (pd.Timestamp(cfg.cfull_end) + pd.Timedelta(days=1)).normalize()
    oos = returns.loc[returns.index >= oos_start]
    oos_summary = summarize(oos, ann=cfg.ann_factor)
    print(f"\n=== Table 2 (OOS, {oos_start.date()}..): prior calibrated on "
          f"{cfg.cfull_start[:4]}-{cfg.cfull_end[:4]}, evaluated out-of-sample ===")
    print(oos_summary.round(2).to_string())
    oos_summary.round(2).to_csv(OUT / "table2_oos_summary.csv")

    # --- Transaction-cost sensitivity (R/R vs per-unit-traded-weight cost) ----
    avg_tov = turnover.mean().round(3)
    print("\n=== Avg daily turnover Σ|Δw| per strategy ===")
    print(avg_tov.to_string())
    sweep = cost_sweep(returns, turnover, bps_levels=(0, 1, 2, 5, 10), ann=cfg.ann_factor)
    print("\n=== R/R net of transaction costs (bps per unit traded weight) ===")
    print(sweep.round(2).to_string())
    sweep.round(3).to_csv(OUT / "cost_sweep_rr.csv")

    # Figure 2: cumulative wealth.
    wealth = (1.0 + returns).cumprod()
    plt.figure(figsize=(9, 5))
    for col in returns.columns:
        plt.plot(wealth.index, wealth[col], label=col)
    plt.yscale("log")
    plt.legend()
    plt.ylabel("Cumulative wealth (log)")
    plt.xlabel("Date")
    plt.title("Cumulative returns by strategy")
    plt.tight_layout()
    plt.savefig(OUT / "figure2_cumulative.png", dpi=130)
    print(f"\nSaved: {OUT/'figure2_cumulative.png'}")

    if not args.no_factors:
        try:
            from leadlag.factors import load_japan_factors, factor_table
            factors = load_japan_factors()
            for model in ("FF3", "CARHART"):
                tbl = factor_table(returns, factors, model=model, ann=cfg.ann_factor)
                cols = (["alpha_pct_yr", "alpha_t", "MKT", "SMB", "HML"]
                        + (["WML"] if model == "CARHART" else []) + ["adj_r2", "nobs"])
                print(f"\n=== {'Table 3' if model=='FF3' else 'Table 4'}: {model} regression ===")
                print(tbl[cols].round(3).to_string())
                tbl.round(4).to_csv(OUT / f"{model.lower()}_regression.csv")
        except Exception as e:
            print(f"\n[factor regression skipped: {type(e).__name__}: {e}]")
            print("  (core Table 2 reproduction above is unaffected.)")


if __name__ == "__main__":
    main()
