"""Lead-lag signal construction (§3.3).

Given the top-K joint eigenvectors split into U.S. and Japan blocks and the
standardized U.S. same-day shock z_U, the signal is

    f      = V_U' z_U                  factor score (eq. 18)
    s_J    = V_J f = (V_J V_U') z_U     Japan next-day signal (eq. 19-20)

with propagation matrix B = V_J V_U' (eq. 21), rank(B) ≤ K (Prop. 1).
"""

from __future__ import annotations

import numpy as np


def factor_score(V_U: np.ndarray, z_U: np.ndarray) -> np.ndarray:
    """f = V_U' z_U  (eq. 18)."""
    return V_U.T @ z_U


def leadlag_signal(V_U: np.ndarray, V_J: np.ndarray, z_U: np.ndarray) -> np.ndarray:
    """s_J = V_J (V_U' z_U)  (eq. 19-20)."""
    return V_J @ factor_score(V_U, z_U)


def propagation_matrix(V_U: np.ndarray, V_J: np.ndarray) -> np.ndarray:
    """B = V_J V_U'  (eq. 21). rank(B) ≤ K and is invariant to the eigenbasis choice."""
    return V_J @ V_U.T
