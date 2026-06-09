"""Proposition 2: the best linear predictor under the idealized model (§3.3, eq. 23-26).

Model: zU = V*_U g + eps_U,  zJ_next = V*_J g + eps_J,  with g ~ (0, I_K),
eps isotropic and independent. The BLP B* = Sigma_JU Sigma_UU^{-1} equals
(1/(1+sigma_U^2)) V*_J V*_U'  (eq. 25). We verify the closed form analytically
and against sampled data.
"""

import numpy as np


def _orthonormal(n, K, rng):
    M = rng.standard_normal((n, K))
    Q, _ = np.linalg.qr(M)
    return Q[:, :K]


def test_blp_closed_form_matches_woodbury():
    rng = np.random.default_rng(7)
    NU, NJ, K = 6, 5, 2
    sigma_U = 0.7
    VU = _orthonormal(NU, K, rng)      # V*_U' V*_U = I_K
    VJ = _orthonormal(NJ, K, rng)

    Sigma_UU = VU @ VU.T + sigma_U**2 * np.eye(NU)
    Sigma_JU = VJ @ VU.T
    B_star = Sigma_JU @ np.linalg.inv(Sigma_UU)

    B_formula = (1.0 / (1.0 + sigma_U**2)) * VJ @ VU.T   # eq. 25
    assert np.allclose(B_star, B_formula, atol=1e-10)
    assert np.linalg.matrix_rank(B_star, tol=1e-9) <= K


def test_blp_recovered_from_samples():
    rng = np.random.default_rng(11)
    NU, NJ, K = 6, 5, 2
    sigma_U = sigma_J = 0.5
    VU = _orthonormal(NU, K, rng)
    VJ = _orthonormal(NJ, K, rng)

    T = 400_000
    g = rng.standard_normal((T, K))
    zU = g @ VU.T + sigma_U * rng.standard_normal((T, NU))
    zJ = g @ VJ.T + sigma_J * rng.standard_normal((T, NJ))

    # Sample BLP: B_hat = cov(zJ, zU) cov(zU)^{-1}.
    Suu = np.cov(zU, rowvar=False)
    Sju = (zJ.T @ zU) / (T - 1) - np.outer(zJ.mean(0), zU.mean(0)) * T / (T - 1)
    B_hat = Sju @ np.linalg.inv(Suu)
    B_star = (1.0 / (1.0 + sigma_U**2)) * VJ @ VU.T

    assert np.allclose(B_hat, B_star, atol=0.02)


def test_topK_eigenspace_carries_cross_market_signal():
    """The PCA propagation matrix B=V_J V_U' from the joint correlation eigenspace
    must carry genuine cross-market predictive power: B @ z_U predicts z_J_next.

    (Note: top-K eigenvectors of a *correlation* matrix span col(D^{-1/2}V*) in the
    standardized metric, not the raw loadings — so we test predictive content,
    which is what the strategy actually uses, rather than raw-loading overlap.)
    """
    from leadlag.subspace import top_eigenvectors
    from leadlag.signal import propagation_matrix

    rng = np.random.default_rng(3)
    NU, NJ, K = 6, 5, 2
    VU = _orthonormal(NU, K, rng)
    VJ = _orthonormal(NJ, K, rng)

    T = 200_000
    g = rng.standard_normal((T, K))
    zU = g @ VU.T + 0.3 * rng.standard_normal((T, NU))
    zJ_next = g @ VJ.T + 0.3 * rng.standard_normal((T, NJ))   # next-day Japan

    # Estimate the joint eigenspace from the paired-sample correlation.
    joint = np.hstack([zU, zJ_next])
    C = np.corrcoef(joint, rowvar=False)
    V_K, _ = top_eigenvectors(C, K)
    B = propagation_matrix(V_K[:NU], V_K[NU:])               # eq. 21

    pred = zU @ B.T                                          # predicted Japan signal
    # Mean per-asset correlation between prediction and realized next-day return.
    corrs = [np.corrcoef(pred[:, j], zJ_next[:, j])[0, 1] for j in range(NJ)]
    assert np.mean(corrs) > 0.5
