"""Portfolio construction, baselines, and the walk-forward backtest (§2.2, §4.3).

Strategies
----------
MOM        : Japan-only in-window mean of close-to-close returns (eq. 31).
PCA_PLAIN  : subspace-regularized PCA with λ=0 (plain PCA of C_t).
PCA_SUB    : the proposed method with λ=0.9.
DOUBLE     : 2x2 median double sort of MOM and PCA_SUB signals.

All share the L=60 window. The signal s_{j,t} formed from information up to U.S.
close on date t is traded on Japan's next common trading day (t+1) using the
Open-to-Close return r^oc_{j,t+1} (eq. 7).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .signal import leadlag_signal
from .subspace import PriorModel, regularized_correlation, top_eigenvectors

STRATEGIES = ["MOM", "PCA_PLAIN", "PCA_SUB", "DOUBLE"]


def ls_weights(signal: pd.Series, q: float) -> pd.Series:
    """Equal-weight long-short weights from a cross-sectional signal (eq. 3-6).

    Long the top-q, short the bottom-q; weights sum to 0 and |weights| sum to 2.
    """
    s = signal.dropna()
    n = len(s)
    k = max(1, int(np.floor(q * n)))
    ranked = s.sort_values(kind="mergesort")
    short_idx = ranked.index[:k]
    long_idx = ranked.index[-k:]
    w = pd.Series(0.0, index=signal.index)
    w.loc[long_idx] = 1.0 / k
    w.loc[short_idx] = -1.0 / k
    return w


def double_sort_weights(mom: pd.Series, pca: pd.Series) -> pd.Series:
    """2x2 median double sort (§4.3 DOUBLE): long High×High, short Low×Low."""
    idx = mom.index.intersection(pca.index)
    mom, pca = mom.loc[idx], pca.loc[idx]
    m_high = mom >= mom.median()
    p_high = pca >= pca.median()
    long_idx = idx[(m_high & p_high).to_numpy()]
    short_idx = idx[((~m_high) & (~p_high)).to_numpy()]
    w = pd.Series(0.0, index=idx)
    # Dollar-neutral by construction: if either leg is empty the double-sort
    # portfolio cannot be formed, so take no position (avoid a one-sided bet).
    if len(long_idx) == 0 or len(short_idx) == 0:
        return w
    w.loc[long_idx] = 1.0 / len(long_idx)
    w.loc[short_idx] = -1.0 / len(short_idx)
    return w


def _corr(window: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Pearson correlation of an all-present window block; returns (C, columns)."""
    cols = list(window.columns)
    C = np.corrcoef(window.to_numpy(), rowvar=False)
    return C, cols


def signals_at(panels, cfg: Config, prior: PriorModel, t: int, *, require_next: bool = True):
    """Compute the cross-sectional signals/weights for signal-date index ``t``.

    Returns a dict with keys ``jp_avail``, ``signals`` ({strategy: Series}),
    ``weights`` ({strategy: Series}), or None if too few assets are available.

    With ``require_next=True`` (backtest), Japan assets must have a realizable
    next-day Open-to-Close (t+1). With ``require_next=False`` (live signal for the
    session after the latest date), only a full L-window is required.
    """
    cc, oc, dates = panels.cc, panels.oc, panels.dates
    us, jp = cfg.us_tickers, cfg.jp_tickers
    L, lam, K, q = cfg.L, cfg.lam, cfg.K, cfg.q
    win = cc.iloc[t - L:t]                # rows t-L .. t-1 (the window W_t)

    us_avail = [u for u in us
                if win[u].notna().all() and not np.isnan(cc.iat[t, cc.columns.get_loc(u)])]
    if require_next:
        jp_avail = [j for j in jp
                    if win[j].notna().all() and not np.isnan(oc.iat[t + 1, oc.columns.get_loc(j)])]
    else:
        jp_avail = [j for j in jp if win[j].notna().all()]
    if len(us_avail) < 2 or len(jp_avail) < 4:
        return None

    avail = us_avail + jp_avail
    win_a = win[avail]
    C_t, cols = _corr(win_a)
    C0_a = prior.C0.loc[avail, avail].to_numpy()
    pos = {c: i for i, c in enumerate(cols)}
    us_rows = [pos[u] for u in us_avail]
    jp_rows = [pos[j] for j in jp_avail]

    # Standardized U.S. same-day shock z_U,t (eq. 17), window stats (eq. 8).
    mu = win_a.mean()
    sd = win_a.std(ddof=0)
    z_U = np.array([(cc.iat[t, cc.columns.get_loc(u)] - mu[u]) / sd[u] for u in us_avail])

    def pca_signal(lmbda: float) -> pd.Series:
        C_reg = regularized_correlation(C_t, C0_a, lmbda)
        V_K, _ = top_eigenvectors(C_reg, K)
        s = leadlag_signal(V_K[us_rows, :], V_K[jp_rows, :], z_U)
        return pd.Series(s, index=jp_avail)

    mom_sig = win_a[jp_avail].mean()                # MOM, Japan in-window mean (eq. 31)
    sub_sig = pca_signal(lam)
    plain_sig = pca_signal(0.0)
    signals = {"MOM": mom_sig, "PCA_PLAIN": plain_sig, "PCA_SUB": sub_sig, "DOUBLE": sub_sig}
    weights = {
        "MOM": ls_weights(mom_sig, q),
        "PCA_PLAIN": ls_weights(plain_sig, q),
        "PCA_SUB": ls_weights(sub_sig, q),
        "DOUBLE": double_sort_weights(mom_sig, sub_sig),
    }
    return {"jp_avail": jp_avail, "signals": signals, "weights": weights}


def run_backtest(panels, cfg: Config, prior: PriorModel, *, return_turnover: bool = False):
    """Walk-forward backtest. Returns a DataFrame of daily (gross) strategy returns.

    Index is the realized (t+1) date; columns are the strategy names. If
    ``return_turnover`` is True, returns ``(returns, turnover)`` where turnover_t
    = Σ_j |w_{j,t} - w_{j,t-1}| is the gross traded weight (used for cost models).
    """
    oc = panels.oc
    dates = panels.dates
    jp = cfg.jp_tickers
    L = cfg.L

    rows: dict[pd.Timestamp, dict[str, float]] = {}
    turns: dict[pd.Timestamp, dict[str, float]] = {}
    zero_jp = pd.Series(0.0, index=jp)
    prev_w: dict[str, pd.Series] = {s: zero_jp for s in STRATEGIES}

    # t indexes the signal date; t+1 is the traded date. Need a full L-window
    # ending at t-1 and a realizable t+1, so t in [L, len-2].
    for t in range(L, len(dates) - 1):
        d_next = dates[t + 1]
        res = signals_at(panels, cfg, prior, t, require_next=True)
        if res is None:
            continue
        jp_avail = res["jp_avail"]
        weights = res["weights"]
        oc_next = oc.iloc[t + 1]

        rrow, trow = {}, {}
        for s, w in weights.items():
            rrow[s] = float((w * oc_next[jp_avail]).sum())
            w_full = w.reindex(jp, fill_value=0.0)
            trow[s] = float((w_full - prev_w[s]).abs().sum())
            prev_w[s] = w_full
        rows[d_next] = rrow
        turns[d_next] = trow

    out = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    out.index.name = "Date"
    out = out[STRATEGIES]
    if return_turnover:
        tov = pd.DataFrame.from_dict(turns, orient="index").sort_index()[STRATEGIES]
        tov.index.name = "Date"
        return out, tov
    return out
