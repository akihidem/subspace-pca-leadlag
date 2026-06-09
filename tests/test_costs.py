"""Tests for the Corwin-Schultz spread estimator and net-of-cost backtest."""

import numpy as np
import pandas as pd

from leadlag.config import Config
from leadlag.subspace import PriorModel
from leadlag.strategy import run_backtest
from leadlag.costs import corwin_schultz_spread, estimate_spreads, net_returns


def test_corwin_schultz_nonnegative_and_recovers_order():
    rng = np.random.default_rng(0)
    n, k = 1500, 3
    dates = pd.bdate_range("2018-01-01", periods=n)
    mid = pd.DataFrame(100.0 + np.cumsum(rng.standard_normal((n, k)) * 0.5, axis=0),
                       index=dates, columns=["A", "B", "C"])
    # Embed half-spreads of 5 / 20 / 50 bps -> High/Low straddle the mid.
    hs = np.array([5, 20, 50]) / 1e4
    intraday = rng.uniform(0, 1, (n, k)) * 0.002  # extra noise in the daily range
    high = mid * (1 + hs + intraday)
    low = mid * (1 - hs - intraday)
    S = corwin_schultz_spread(high, low)
    assert (S.to_numpy()[~np.isnan(S.to_numpy())] >= -1e-12).all()   # non-negative
    est = S.mean()
    # Estimated spread ranks the assets in the right order (A < B < C).
    assert est["A"] < est["B"] < est["C"]


def test_corwin_schultz_handles_missing():
    dates = pd.bdate_range("2020-01-01", periods=50)
    high = pd.DataFrame({"X": np.linspace(10, 11, 50)}, index=dates)
    low = high * 0.99
    high.iloc[:10] = np.nan          # pre-listing gap
    low.iloc[:10] = np.nan
    S = corwin_schultz_spread(high, low)
    assert S.notna().sum().item() > 0  # still produces estimates after the gap


def _synth_panels(cfg, n_days=700, seed=1):
    rng = np.random.default_rng(seed)
    us, jp = cfg.us_tickers, cfg.jp_tickers
    NU, NJ, K = len(us), len(jp), cfg.K
    qu, _ = np.linalg.qr(rng.standard_normal((NU, K)))
    qj, _ = np.linalg.qr(rng.standard_normal((NJ, K)))
    VU, VJ = qu[:, :K], qj[:, :K]
    dates = pd.bdate_range("2016-01-01", periods=n_days)
    g = rng.standard_normal((n_days, K))
    cc_us = g @ VU.T * 0.01 + 0.004 * rng.standard_normal((n_days, NU))
    cc_jp = 0.006 * rng.standard_normal((n_days, NJ))
    oc_jp = np.zeros((n_days, NJ))
    oc_jp[1:] = (g[:-1] @ VJ.T) * 0.01 + 0.004 * rng.standard_normal((n_days - 1, NJ))
    cc = pd.DataFrame(np.hstack([cc_us, cc_jp]), index=dates, columns=us + jp)

    class P:
        pass
    p = P()
    p.cc = cc
    p.oc = pd.DataFrame(oc_jp, index=dates, columns=jp)
    p.dates = cc.index
    p.cfull = cc.iloc[:250].corr()
    return p


def test_net_returns_reduce_with_spread():
    cfg = Config(L=60, K=3, lam=0.9, q=0.3)
    p = _synth_panels(cfg)
    prior = PriorModel.fit(cfg, p.cfull)
    gross = run_backtest(p, cfg, prior)

    zero = pd.Series(0.0, index=cfg.jp_tickers)
    net0 = net_returns(p, cfg, prior, zero)
    net_hi = net_returns(p, cfg, prior, pd.Series(10 / 1e4, index=cfg.jp_tickers))  # 10bps one-way

    # Zero cost == gross; positive cost lowers the mean return of every strategy.
    assert np.allclose(net0["PCA_SUB"].to_numpy(), gross["PCA_SUB"].to_numpy(), atol=1e-12)
    assert net_hi["PCA_SUB"].mean() < net0["PCA_SUB"].mean()
