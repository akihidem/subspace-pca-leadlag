"""Structural properties of the prior subspace and prior correlation (§3.1)."""

import numpy as np
import pandas as pd

from leadlag.config import DEFAULT
from leadlag.subspace import build_prior_subspace, prior_eigenvalues, build_C0, PriorModel


def test_V0_orthonormal():
    V0 = build_prior_subspace(DEFAULT)
    G = V0.to_numpy().T @ V0.to_numpy()
    assert np.allclose(G, np.eye(3), atol=1e-10)


def test_V0_directions_have_intended_signs():
    V0 = build_prior_subspace(DEFAULT)
    # Global factor: all loadings same sign (constant direction).
    g = V0["global"].to_numpy()
    assert np.all(g > 0) or np.all(g < 0)
    # Country spread: U.S. block and Japan block carry opposite mean sign.
    us = V0["country"].iloc[: DEFAULT.n_us].mean()
    jp = V0["country"].iloc[DEFAULT.n_us:].mean()
    assert np.sign(us) == -np.sign(jp)


def _toy_cfull(tickers, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((500, len(tickers)))
    C = np.corrcoef(X, rowvar=False)
    return pd.DataFrame(C, index=tickers, columns=tickers)


def test_C0_unit_diagonal_symmetric_low_rank():
    V0 = build_prior_subspace(DEFAULT)
    Cf = _toy_cfull(DEFAULT.all_tickers)
    D0 = prior_eigenvalues(V0, Cf)
    C0 = build_C0(V0, D0).to_numpy()
    assert np.allclose(np.diag(C0), 1.0, atol=1e-12)          # eq. 12
    assert np.allclose(C0, C0.T, atol=1e-12)                  # symmetric
    # C0_raw = V0 diag(D0) V0' has rank <= K0; normalization preserves rank.
    rank = np.linalg.matrix_rank(C0, tol=1e-8)
    assert rank <= DEFAULT.K0


def test_priormodel_fit_runs_on_subset_cfull():
    # C_full only covers assets listed during 2010-2014 (drop XLC, XLRE).
    avail = [t for t in DEFAULT.all_tickers if t not in ("XLC", "XLRE")]
    Cf = _toy_cfull(avail)
    pm = PriorModel.fit(DEFAULT, Cf)
    assert pm.C0.shape == (len(DEFAULT.all_tickers), len(DEFAULT.all_tickers))
    assert np.allclose(np.diag(pm.C0.to_numpy()), 1.0)
