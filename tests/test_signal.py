"""Proposition 1 properties: low rank, sign/basis invariance of the signal (§3.3)."""

import numpy as np

from leadlag.signal import propagation_matrix, leadlag_signal, factor_score


def _random_blocks(NU=6, NJ=5, K=3, seed=1):
    rng = np.random.default_rng(seed)
    # Orthonormal top-K eigenvectors of a symmetric joint matrix.
    A = rng.standard_normal((NU + NJ, NU + NJ))
    A = A + A.T
    _, vecs = np.linalg.eigh(A)
    V_K = vecs[:, :K]
    return V_K[:NU], V_K[NU:], rng


def test_rank_le_K():
    V_U, V_J, _ = _random_blocks(K=3)
    B = propagation_matrix(V_U, V_J)
    assert np.linalg.matrix_rank(B, tol=1e-9) <= 3       # eq. 22


def test_sign_flip_invariance():
    V_U, V_J, _ = _random_blocks(K=3)
    flip = np.diag([-1.0, 1.0, -1.0])
    B = propagation_matrix(V_U, V_J)
    B_flipped = propagation_matrix(V_U @ flip, V_J @ flip)
    assert np.allclose(B, B_flipped, atol=1e-12)


def test_basis_rotation_invariance():
    V_U, V_J, rng = _random_blocks(K=3)
    # Any orthogonal rotation Q of the K-dim eigenbasis leaves B = V_J V_U' fixed.
    M = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(M)
    B = propagation_matrix(V_U, V_J)
    B_rot = propagation_matrix(V_U @ Q, V_J @ Q)
    assert np.allclose(B, B_rot, atol=1e-10)


def test_signal_equals_B_times_z():
    V_U, V_J, rng = _random_blocks(K=3)
    z = rng.standard_normal(V_U.shape[0])
    s1 = leadlag_signal(V_U, V_J, z)
    s2 = propagation_matrix(V_U, V_J) @ z
    assert np.allclose(s1, s2, atol=1e-12)
    assert np.allclose(s1, V_J @ factor_score(V_U, z), atol=1e-12)
