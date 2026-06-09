"""Subspace-regularized PCA core (§3.1-§3.2).

Pipeline
--------
1. Build the prior orthonormal subspace V0 = [global, country-spread, cyclical-
   defensive]  (eq. before 10).
2. Estimate prior eigenvalues D0 = diag(V0' C_full V0)  (eq. 10) and the target
   prior correlation C0 = normalize(V0 D0 V0')  (eq. 11-12), unit-diagonal,
   rank ≤ K0.
3. At each window: C_reg = (1-λ) C_t + λ C0  (eq. 13); take the top-K eigenvectors
   of C_reg  (eq. 14-16).

Everything is keyed by ticker so that a time-varying available universe (XLC/XLRE
enter late) can be handled by submatrix selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config


# --- §3.1 prior subspace ------------------------------------------------------

def _orthonormalize(cols: np.ndarray) -> np.ndarray:
    """Modified Gram-Schmidt: return column-orthonormal matrix (same span order)."""
    Q = np.zeros_like(cols, dtype=float)
    for k in range(cols.shape[1]):
        v = cols[:, k].astype(float).copy()
        for j in range(k):
            v -= (Q[:, j] @ v) * Q[:, j]
        nrm = np.linalg.norm(v)
        if nrm < 1e-12:
            raise ValueError(f"prior vector {k} is degenerate after orthogonalization")
        Q[:, k] = v / nrm
    return Q


def build_prior_subspace(cfg: Config) -> pd.DataFrame:
    """V0 ∈ R^{N×K0}: [global, country-spread, cyclical-defensive], columns orthonormal.

    Returned as a DataFrame indexed by ticker (U.S. block then Japan block).
    """
    tickers = cfg.all_tickers
    n, n_us = len(tickers), cfg.n_us

    v_global = np.ones(n)
    v_country = np.concatenate([np.ones(n_us), -np.ones(n - n_us)])  # U.S. +, Japan -
    signs = cfg.cyc_def_signs()
    v_cycdef = np.array([signs[t] for t in tickers], dtype=float)

    raw = np.column_stack([v_global, v_country, v_cycdef])
    V0 = _orthonormalize(raw)
    return pd.DataFrame(V0, index=tickers, columns=["global", "country", "cyc_def"])


# --- §3.1 prior correlation target C0 ----------------------------------------

def prior_eigenvalues(V0: pd.DataFrame, C_full: pd.DataFrame) -> np.ndarray:
    """D0 diagonal (eq. 10): variance of C_full along each prior direction.

    C_full may cover a subset of assets (e.g. those listed during 2010-2014);
    the matching rows of V0 are used.
    """
    avail = [t for t in V0.index if t in C_full.index]
    Vsub = V0.loc[avail].to_numpy()
    Cf = C_full.loc[avail, avail].to_numpy()
    d = np.diag(Vsub.T @ Cf @ Vsub)
    return np.clip(d, 1e-8, None)


def build_C0(V0: pd.DataFrame, D0: np.ndarray) -> pd.DataFrame:
    """Prior correlation C0 (eq. 11-12): normalize(V0 diag(D0) V0') to unit diagonal."""
    V = V0.to_numpy()
    C_raw = V @ np.diag(D0) @ V.T
    d = np.diag(C_raw).copy()
    inv_sqrt = 1.0 / np.sqrt(d)
    C0 = C_raw * np.outer(inv_sqrt, inv_sqrt)
    np.fill_diagonal(C0, 1.0)  # enforce exact unit diagonal (eq. 12 last line)
    return pd.DataFrame(C0, index=V0.index, columns=V0.index)


@dataclass
class PriorModel:
    """Holds the structural prior subspace V0 and prior correlation C0."""
    V0: pd.DataFrame
    C0: pd.DataFrame
    D0: np.ndarray

    @classmethod
    def fit(cls, cfg: Config, C_full: pd.DataFrame) -> "PriorModel":
        V0 = build_prior_subspace(cfg)
        D0 = prior_eigenvalues(V0, C_full)
        C0 = build_C0(V0, D0)
        return cls(V0=V0, C0=C0, D0=D0)


# --- §3.2 regularized PCA -----------------------------------------------------

def regularized_correlation(C_t: np.ndarray, C0: np.ndarray, lam: float) -> np.ndarray:
    """C_reg = (1-λ) C_t + λ C0  (eq. 13)."""
    return (1.0 - lam) * C_t + lam * C0


def top_eigenvectors(C: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-K eigenvectors/eigenvalues of a symmetric matrix, descending (eq. 14-16)."""
    C = 0.5 * (C + C.T)  # symmetrize against round-off
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    idx = order[:K]
    return vecs[:, idx], vals[idx]
