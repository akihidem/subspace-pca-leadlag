"""Portfolio constraints (§2.2), metrics (§4.2), and a synthetic end-to-end check."""

import numpy as np
import pandas as pd

from leadlag.config import Config
from leadlag.strategy import ls_weights, double_sort_weights, run_backtest
from leadlag.subspace import PriorModel
from leadlag.metrics import max_drawdown, annual_return, summarize


def test_ls_weights_constraints():
    s = pd.Series(np.arange(17.0), index=[f"a{i}" for i in range(17)])
    w = ls_weights(s, q=0.3)
    assert abs(w.sum()) < 1e-12             # sum w = 0  (eq. 6)
    assert abs(w.abs().sum() - 2.0) < 1e-12  # sum |w| = 2 (eq. 6)
    # Top names long, bottom names short.
    assert w.iloc[-1] > 0 and w.iloc[0] < 0


def test_double_sort_balanced():
    rng = np.random.default_rng(0)
    idx = [f"a{i}" for i in range(17)]
    m = pd.Series(rng.standard_normal(17), index=idx)
    p = pd.Series(rng.standard_normal(17), index=idx)
    w = double_sort_weights(m, p)
    assert abs(w.sum()) < 1e-9
    assert w.abs().sum() > 0


def test_double_sort_flat_when_a_leg_is_empty():
    # Perfectly rank-agreeing signals -> High×High and Low×Low partition the names,
    # but High×Low / Low×High are empty; a one-sided portfolio must be avoided.
    idx = [f"a{i}" for i in range(6)]
    s = pd.Series(np.arange(6.0), index=idx)
    w = double_sort_weights(s, s.copy())  # identical ranks
    # Either a balanced book or flat — never a one-sided net exposure.
    assert abs(w.sum()) < 1e-12


def test_max_drawdown_known():
    # +10%, then -50% peak-to-trough, then recover: MDD = 50%.
    r = pd.Series([0.10, -0.50, 0.20])
    assert abs(max_drawdown(r) - 50.0) < 1e-9


def test_annual_return_sign():
    r = pd.Series([0.001] * 252)
    assert annual_return(r, ann=252) > 0


# --- Synthetic end-to-end: planted lead-lag must be captured by PCA_SUB --------

def _synthetic_panels(cfg: Config, n_days=900, seed=42):
    """US shock at t drives JP Open-to-Close at t+1 through a known common factor.

    Returns a lightweight object exposing .cc, .oc, .dates like data.Panels.
    """
    rng = np.random.default_rng(seed)
    us, jp = cfg.us_tickers, cfg.jp_tickers
    NU, NJ, K = len(us), len(jp), cfg.K

    # Common loadings (column-orthonormal blocks).
    qu, _ = np.linalg.qr(rng.standard_normal((NU, K)))
    qj, _ = np.linalg.qr(rng.standard_normal((NJ, K)))
    VU, VJ = qu[:, :K], qj[:, :K]

    dates = pd.bdate_range("2015-01-01", periods=n_days)
    g = rng.standard_normal((n_days, K))            # common factor realized in US at t
    cc_us = g @ VU.T * 0.01 + 0.004 * rng.standard_normal((n_days, NU))
    cc_jp = 0.006 * rng.standard_normal((n_days, NJ))  # JP close-to-close (noise)
    # JP Open-to-Close at t+1 carries the *previous day's* US common factor.
    oc_jp = np.zeros((n_days, NJ))
    oc_jp[1:] = (g[:-1] @ VJ.T) * 0.01 + 0.004 * rng.standard_normal((n_days - 1, NJ))

    cc = pd.DataFrame(np.hstack([cc_us, cc_jp]), index=dates, columns=us + jp)
    oc = pd.DataFrame(oc_jp, index=dates, columns=jp)

    class P:
        pass
    p = P()
    p.cc, p.oc, p.dates = cc, oc, cc.index
    # Prior C_full from the same generated cc (subset emulating 2010-2014 window).
    p.cfull = cc.iloc[:300].corr()
    return p


def test_synthetic_leadlag_is_captured():
    cfg = Config(L=60, K=3, lam=0.9, q=0.3)
    p = _synthetic_panels(cfg)
    prior = PriorModel.fit(cfg, p.cfull)
    rets = run_backtest(p, cfg, prior)
    summ = summarize(rets, ann=252)

    # The planted predictive structure must yield a positive PCA_SUB R/R, and
    # PCA_SUB should beat pure-noise momentum on risk-adjusted terms.
    assert summ.loc["PCA_SUB", "AR"] > 0
    assert summ.loc["PCA_SUB", "R/R"] > summ.loc["MOM", "R/R"]
    # Mean PCA_SUB return strictly positive (captures the spillover).
    assert rets["PCA_SUB"].mean() > 0


def test_turnover_and_costs():
    from leadlag.metrics import apply_costs, cost_sweep

    cfg = Config(L=60, K=3, lam=0.9, q=0.3)
    p = _synthetic_panels(cfg)
    prior = PriorModel.fit(cfg, p.cfull)
    rets, tov = run_backtest(p, cfg, prior, return_turnover=True)

    assert list(rets.columns) == list(tov.columns)
    assert (tov.to_numpy() >= -1e-12).all()            # turnover is non-negative
    assert tov["PCA_SUB"].mean() > 0                   # the book actually trades
    # Zero-cost equals gross; positive cost never increases returns.
    assert apply_costs(rets, tov, 0.0).equals(rets)
    net = apply_costs(rets, tov, 10.0)
    assert (net <= rets + 1e-12).to_numpy().all()
    # R/R is monotonically non-increasing in the cost level.
    sweep = cost_sweep(rets, tov, bps_levels=(0, 5, 10))
    assert sweep.loc["0bps", "PCA_SUB"] >= sweep.loc["10bps", "PCA_SUB"] - 1e-9
