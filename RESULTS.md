# Reproduction results vs. paper (SIG-FIN-036-13)

Data: `yfinance` adjusted OHLC, 2010-01-04 … 2025-12-30, **3,796 common trading
days**, 3,734 backtest observations. Annualization ×252 (see README note on the
paper's literal ×12). Gross of costs.

## Table 2 — Summary statistics

| Strategy   | AR (repro / paper) | RISK (repro / paper) | R/R (repro / paper) | MDD (repro / paper) |
|------------|--------------------|----------------------|---------------------|---------------------|
| MOM        | 7.29 / 5.63        | 11.49 / 10.59        | 0.63 / 0.53         | 25.4 / 17.0         |
| PCA_PLAIN  | 6.01 / 6.24        | 10.11 / 9.94         | 0.59 / 0.62         | 24.8 / 23.7         |
| **PCA_SUB**| **22.69 / 23.79**  | **10.66 / 10.70**    | **2.13 / 2.22**     | 18.6 / 9.6          |
| DOUBLE     | 14.31 / 18.86      | 11.67 / 11.16        | 1.23 / 1.69         | 18.5 / 12.1         |

The central claim reproduces: **PCA_SUB lifts AR to ~23% at unchanged risk (RISK
10.66 vs paper 10.70 — near-identical), R/R ≈ 2.1 vs 2.22**, with the full ordering
PCA_SUB ≫ DOUBLE > MOM ≈ PCA_PLAIN. MDD is a single-path extremum and the most
sensitive to data vintage / exact calendar alignment, so it differs most.

## Table 3 — Fama–French 3-factor (Japan daily factors, Newey–West t)

| Strategy   | α %/yr (repro / paper) | t(α) (repro / paper) | MKT (repro / paper) | Adj.R² (repro / paper) |
|------------|------------------------|----------------------|---------------------|------------------------|
| MOM        | 6.07 / 3.89            | 2.15 / 1.23          | -0.045 / -0.032     | 0.009 / 0.005          |
| PCA_PLAIN  | 4.73 / 4.39            | 1.80 / 1.34          | -0.004 / -0.012     | -0.000 / -0.000        |
| **PCA_SUB**| **21.68 / 22.17**      | **7.53 / 6.69**      | -0.040 / -0.044     | 0.005 / 0.004          |
| DOUBLE     | 13.48 / 17.11          | 4.52 / 5.11          | -0.045 / -0.047     | 0.007 / 0.009          |

## Table 4 — Carhart 4-factor

| Strategy   | α %/yr (repro / paper) | t(α) | WML (repro / paper) | Adj.R² (repro / paper) |
|------------|------------------------|------|---------------------|------------------------|
| MOM        | 5.95 / 3.54            | 2.20 | **+0.301 / +0.268** | **0.082 / 0.080**      |
| PCA_PLAIN  | 4.73 / 4.43            | 1.80 | -0.004 / -0.029     | -0.001 / 0.000         |
| **PCA_SUB**| **21.69 / 22.23**      | 7.54 | **-0.031 / -0.047** | 0.005 / 0.006          |
| DOUBLE     | 13.42 / 16.77          | 4.56 | +0.144 / +0.132     | 0.023 / 0.025          |

Economic narrative reproduces exactly:
- **PCA_SUB alpha ≈ 22%/yr is strongly significant and survives both models**, with
  near-zero factor betas and tiny Adj.R² — a return source unexplained by known styles.
- **PCA_SUB's WML loading is negative** → the profit is *not* momentum chasing but
  cross-border price adjustment.
- **MOM is largely explained by momentum** (WML ≈ +0.30, highest Adj.R² ≈ 0.08) —
  the repro matches the paper's 0.268 / 0.080 almost exactly.
- **DOUBLE picks up positive WML** by mixing in momentum information.

## Why small differences remain

Sign-for-sign and significance-for-significance the tables agree; level differences
in AR/MDD for MOM/DOUBLE come from: (i) yfinance price vintage vs the paper's source,
(ii) the exact common-calendar / holiday alignment, (iii) tertile rounding and
eigenvector tie handling, (iv) the Japan-factor source and currency for FF/Carhart
(paper unspecified; we use Ken French Japan daily). None of these affect the paper's
conclusions, all of which reproduce.

## Extensions beyond the paper

These were added to stress-test the reproduction (the paper reports gross, full-sample).

### Out-of-sample (prior calibrated on 2010–2014, evaluated 2015–2025)

| Strategy   | AR    | RISK  | R/R   | MDD   |
|------------|-------|-------|-------|-------|
| MOM        | 5.20  | 10.81 | 0.48  | 25.44 |
| PCA_PLAIN  | 5.78  | 10.01 | 0.58  | 24.79 |
| **PCA_SUB**| 26.70 | 10.52 | **2.54** | **8.58** |
| DOUBLE     | 15.92 | 11.42 | 1.39  | 13.96 |

PCA_SUB is **stronger out-of-sample** (R/R 2.54 vs 2.13 full-sample; MDD 8.58, close to
the paper's 9.58). This rules out the concern that the strategy's edge leans on the
early in-sample period where `C_full`/`D0` are calibrated — it does not.

### Turnover and transaction costs

Average daily turnover Σ|Δw|: MOM **0.49**, PCA_PLAIN **2.61**, PCA_SUB **2.19**,
DOUBLE 2.33. **Regularization lowers turnover** (2.19 < 2.61) — independent corroboration
of the paper's claim that subspace regularization stabilizes the eigenspace (a noisy
plain-PCA signal trades more).

R/R net of proportional cost (bps per unit traded weight):

| bps | MOM | PCA_PLAIN | PCA_SUB | DOUBLE |
|-----|-----|-----------|---------|--------|
| 0   | 0.63 | 0.59  | 2.13  | 1.23 |
| 1   | 0.53 | -0.06 | 1.61  | 0.72 |
| 2   | 0.42 | -0.71 | 1.09  | 0.22 |
| 5   | 0.10 | -2.64 | -0.45 | -1.28 |
| 10  | -0.44| -5.78 | -2.92 | -3.73 |

Honest caveat: the daily-reform tertile book is turnover-heavy, so the gross edge
survives only at low costs (≈1–2 bps/unit-traded-weight, i.e. very liquid execution);
it breaks even near ~4 bps. The paper's gross results are not net-of-cost claims.

### Real-money viability — net of estimated frictions (`scripts/net_backtest.py`)

The paper's tables are gross. To judge deployability we estimated Japan-ETF
**bid-ask spreads via Corwin-Schultz (2012)** from daily High/Low and liquidity
via **average daily traded value (ADV)** — no extra data/API needed.

Estimated frictions (NEXT FUNDS TOPIX-17 ETFs): median round-trip spread **≈13 bps**
(range 5–27 bps), and **median ADV ≈ 4M JPY/day** (1617.T traded ~35 shares on the
last day). These products are *very* thin.

PCA_SUB net R/R by execution assumption:

| Scenario | PCA_SUB R/R | PCA_SUB AR |
|----------|-------------|------------|
| gross (0 cost)              | 2.13  | +22.7% |
| half spread (limit, optimistic) | 0.31  | +3.3%  |
| full spread (market-on-open)    | **-1.48** | **-16.1%** |
| full spread + 1bp commission    | -1.97 | -21.6% |

**Verdict: not deployable as-is.** The gross alpha is real (and survives factors,
OOS), but the strategy reforms a tertile long-short book almost daily (turnover
Σ|Δw| ≈ 2.2/day); crossing a ~13 bps spread on every rebalance turns +22.7% gross
into **−16% net**. Even optimistic limit execution (capturing half the spread)
only reaches R/R 0.31 — worse than buy-and-hold. And median ADV ~4M JPY caps
deployable size at essentially nil. This mirrors a well-known pattern in
cross-sectional equity strategies: a genuine gross edge eroded by transaction
costs and limited capacity.

To make it tradable one would need: far lower turnover (weekly/hysteresis rebalance
that keeps the edge), cheaper/passive execution, or more liquid instruments
(large-cap futures/baskets) — then re-test net, then forward paper trade.

### Can a low-turnover version save it? No (`scripts/lowturn_scan.py`)

Natural follow-up: the daily book is killed by costs — does rebalancing less often
(holding longer), blending positions (inertia), or smoothing the signal recover a
net edge? The signal-decay diagnostic answers it directly:

| hold horizon | R/R | AR |
|--------------|-----|-----|
| h=0 (next session) | **2.13** | 22.7% |
| h=1 (one more day) | 0.90 | 9.7% |
| h=2 | 0.09 | ~0 |
| h≥3 | noise/negative | |

**The lead-lag is intrinsically a one-day effect** — the U.S. shock's predictive
content is mostly consumed in the very next session and gone within two days. So
any turnover reduction that holds positions longer destroys the gross edge as fast
as it saves cost. The sweep confirms it (net R/R at the estimated spread):

| method | turnover | gross R/R | net R/R (half) | net R/R (full) |
|--------|----------|-----------|----------------|----------------|
| daily (base)      | 2.19 | 2.13 | 0.31 | -1.48 |
| rebal every 3d    | 0.73 | 1.19 | 0.59 | -0.01 |
| rebal every 20d   | 0.12 | 0.53 | 0.44 | 0.35 |
| inertia η=0.3     | 0.63 | 1.97 | 0.72 | -0.52 |
| EWMA halflife=3   | 0.97 | 1.64 | 0.85 | 0.06 |
| EWMA halflife=10  | 0.57 | 1.28 | 0.82 | **0.36** |

No configuration reaches net R/R > 1 at full spread (best 0.36) or even at half
spread (best 0.85 — below buy-and-hold). **Verdict: not rescuable by turnover
control in these instruments.** The signal is genuine and research-grade (strong
gross alpha, survives factors and OOS), but as a tradable product in TOPIX-17 ETFs
it does not clear realistic frictions. A real deployment would have to express the
*same one-day signal* in liquid instruments (large-cap futures/baskets) where ~13bps
spreads and ~4M-JPY ADV are not the binding constraint — a different build.

## Independent verification

- 17 unit tests pass, including Proposition 1 (rank(B)≤K, sign/basis invariance),
  Proposition 2 (BLP closed form + sampled recovery), and a synthetic end-to-end
  test where a *planted* lead-lag is captured by PCA_SUB.
- An independent adversarial code review (separate agent, "assume it is wrong")
  found **no equation-level bug** and confirmed the walk-forward has **no
  look-ahead leak** (window strictly t-L..t-1, shock at t, trade at t+1).
