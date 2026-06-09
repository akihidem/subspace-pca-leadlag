#!/usr/bin/env python
"""Paper-trading view of the PCA_SUB lead-lag strategy.

Shows (1) the LIVE basket the strategy would hold next session given the latest
data, and (2) a recent paper-trading track record (realized daily P&L, baskets).

Usage:
    python scripts/paper_trade.py                 # PCA_SUB, last 15 sessions
    python scripts/paper_trade.py --strategy MOM --days 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from leadlag.config import DEFAULT, JP_NAMES
from leadlag.data import build_panels
from leadlag.backtest import build_cfull
from leadlag.subspace import PriorModel
from leadlag.strategy import run_backtest, signals_at
from leadlag.metrics import annual_return, annual_risk, risk_return, max_drawdown


def _names(tickers) -> str:
    return ", ".join(f"{t}({JP_NAMES.get(t, t)})" for t in tickers)


def _basket(weights: pd.Series):
    longs = sorted(weights[weights > 0].index, key=lambda t: -weights[t])
    shorts = sorted(weights[weights < 0].index, key=lambda t: weights[t])
    return longs, shorts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="PCA_SUB",
                    choices=["PCA_SUB", "MOM", "PCA_PLAIN", "DOUBLE"])
    ap.add_argument("--days", type=int, default=15, help="recent sessions to log")
    args = ap.parse_args()
    strat = args.strategy
    cfg = DEFAULT

    panels = build_panels(cfg)
    prior = PriorModel.fit(cfg, build_cfull(panels, cfg))
    dates = panels.dates

    # ---- (1) LIVE basket: signal from the latest date, traded next session ----
    t_live = len(dates) - 1
    live = None
    while t_live > cfg.L and live is None:
        live = signals_at(panels, cfg, prior, t_live, require_next=False)
        if live is None:
            t_live -= 1
    asof = dates[t_live]
    w_live = live["weights"][strat]
    longs, shorts = _basket(w_live)

    print("=" * 68)
    print(f"PAPER TRADE — strategy: {strat}")
    print(f"As-of (signal date, U.S. close): {asof.date()}")
    print(f"Target book for the NEXT Japan session (Open->Close):")
    print(f"  LONG  ({len(longs)}): {_names(longs)}")
    print(f"  SHORT ({len(shorts)}): {_names(shorts)}")
    print(f"  (equal weight, dollar-neutral: each long +{1/len(longs):.3f}, "
          f"each short -{1/len(shorts):.3f})")
    print("=" * 68)

    # ---- (2) Recent realized paper-trade track record -----------------------
    rets = run_backtest(panels, cfg, prior)[strat].dropna()
    for label, r in [("Full sample", rets),
                     ("Last 252d", rets.tail(252)),
                     (f"Last {args.days}d", rets.tail(args.days))]:
        print(f"{label:<12} n={len(r):>4}  AR={annual_return(r):6.2f}%  "
              f"RISK={annual_risk(r):5.2f}%  R/R={risk_return(r):5.2f}  "
              f"MDD={max_drawdown(r):5.2f}%  cum={((1+r).prod()-1)*100:6.2f}%")

    print(f"\n--- Last {args.days} realized sessions ({strat}) ---")
    print(f"{'TradeDate':<12}{'Ret%':>7}  Long / Short baskets")
    last_t = [t for t in range(len(dates) - 1 - args.days, len(dates) - 1) if t >= cfg.L]
    for t in last_t:
        res = signals_at(panels, cfg, prior, t, require_next=True)
        if res is None:
            continue
        d_next = dates[t + 1]
        w = res["weights"][strat]
        lg, sh = _basket(w)
        oc_next = panels.oc.iloc[t + 1]
        r = float((w * oc_next[res["jp_avail"]]).sum()) * 100
        lg_s = "+".join(JP_NAMES.get(x, x) for x in lg)
        sh_s = "+".join(JP_NAMES.get(x, x) for x in sh)
        print(f"{str(d_next.date()):<12}{r:>7.2f}  L:{lg_s}  /  S:{sh_s}")


if __name__ == "__main__":
    main()
