# Lead-lag strategies for Japanese and U.S. sectors using subspace-regularized PCA

Reproduction / implementation of:

> 中川 慧, 竹本 悠城, 久保 健治, 加藤 真大,
> **「部分空間正則化付き主成分分析を用いた日米業種リードラグ投資戦略」**,
> 人工知能学会第二種研究会資料 金融情報学研究会 (SIG-FIN), **SIG-FIN-036-13**, 2026.
> [J-STAGE PDF](https://www.jstage.jst.go.jp/article/jsaisigtwo/2026/FIN-036/2026_76/_pdf/-char/ja)

> **Disclaimer.** This is an **independent, educational re-implementation** of the
> method described in the paper above. It is not affiliated with or endorsed by the
> authors or their institutions, and the paper PDF is not redistributed here. The
> code is for **research and education only — not investment advice**. Backtests are
> historical, gross of most frictions, and (as `RESULTS.md` documents) the strategy
> is **not profitable net of realistic costs** in the instruments studied. No
> warranty; use at your own risk. Market data is fetched by the user from third
> parties (Yahoo Finance, Ken French data library) under those providers' terms.

## Idea

U.S. and Japanese trading hours do not overlap. Information that is fully reflected
in the U.S. close on day *t* spills over into the Japanese market from the open of
day *t+1*. The strategy uses **same-day Close-to-Close returns of U.S. sector ETFs**
to predict **next-day Open-to-Close returns of Japanese sector ETFs**.

The predictive signal is a **low-rank linear predictor** built from the top-K
eigenvectors of the *joint* U.S.–Japan correlation matrix, regularized toward an
economically meaningful **prior subspace** (global / country-spread /
cyclical-defensive). Under an idealized common-factor model the predictor coincides
with the **best linear forecast** (Propositions 1–2).

## Method (paper sections in brackets)

1. **Returns** [§2.1] — `r^cc` Close-to-Close (PCA estimation), `r^oc` Open-to-Close
   (Japan strategy returns).
2. **Prior subspace** `V0` [§3.1] — orthonormal columns: global `∝1`,
   country-spread `(1_US, -1_JP)`, cyclical−defensive sign vector.
3. **Prior correlation** `C0` [§3.1] — `D0 = diag(V0' C_full V0)`,
   `C0 = normalize(V0 D0 V0')`, unit diagonal, rank ≤ K0.
4. **Regularized PCA** [§3.2] — `C_reg = (1-λ) C_t + λ C0` (λ=0.9), top-K=3
   eigenvectors, split into U.S./Japan blocks.
5. **Signal** [§3.3] — factor score `f = V_U' z_U`, signal `s_J = V_J f = B z_U`
   with propagation matrix `B = V_J V_U'`, `rank(B) ≤ K`.
6. **Portfolio** [§2.2] — equal-weight long-short, top/bottom tertile (q=0.3),
   traded on Japan's next common trading day.

### Baselines [§4.3]
`MOM` (Japan-only in-window mean) · `PCA_PLAIN` (λ=0) · `PCA_SUB` (proposed, λ=0.9) ·
`DOUBLE` (2×2 median double sort of MOM × PCA_SUB).

## Universe [§4.1]

- **U.S. (11)** Select Sector SPDR: XLB XLE XLF XLI XLK XLP XLU XLV XLY XLC XLRE.
- **Japan (17)** NEXT FUNDS TOPIX-17: 1617.T … 1633.T.
- Period 2010-01 … 2025-12, common (U.S. ∩ Japan) trading days only.
- Prices via `yfinance` with `auto_adjust=True` (split/dividend adjusted).

## Layout

```
src/leadlag/
  config.py     universe, sector labels, hyper-parameters
  data.py       yfinance download + cache, aligned cc/oc return panels
  subspace.py   V0, C0, regularized PCA (§3.1-§3.2)
  signal.py     factor score, lead-lag signal, propagation matrix (§3.3)
  strategy.py   long-short weights, baselines, walk-forward backtest (§2.2,§4.3)
  metrics.py    AR / RISK / R/R / MDD (§4.2)
  factors.py    FF3 / Carhart Newey-West regressions (§4.4)
  backtest.py   high-level driver
scripts/
  fetch_data.py     download & cache all tickers
  run_backtest.py   produce Table 2, Figure 2, factor tables
tests/              math + pipeline unit tests (Prop 1/2, invariances)
```

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .            # or: pip install numpy pandas scipy statsmodels matplotlib yfinance
python scripts/fetch_data.py
python scripts/run_backtest.py
python scripts/paper_trade.py          # live next-session basket + recent track record
python scripts/net_backtest.py         # net-of-cost viability (Corwin-Schultz spread + ADV)
python scripts/lowturn_scan.py         # signal decay + low-turnover sweep (can costs be beaten?)
pytest -q
```

Outputs are written to `outputs/` (summary CSVs, `figure2_cumulative.png`).

## Implementation notes / deviations (documented, not hidden)

- **Annualization.** The paper prints formulas (27)–(29) with a factor of **12**,
  but the regressions state the dependent variable is the *daily* strategy return
  and the reported R/R≈2.22 only reconciles with daily data under **√252** scaling.
  The "12" is a copy-paste artifact from the monthly template of ref [20] (RM-CVaR);
  we annualize daily (`ann_factor=252`, configurable).
- **Late-listed ETFs.** XLRE (2015-10) and XLC (2018-06) enter the universe when
  they have a full 60-day window; `C_full`/`D0` are estimated on the assets that
  traded in 2010–2014, and the structural prior `C0` covers all 28 assets via their
  `V0` loadings. The walk-forward uses the time-*t* available universe
  (`J_{t+1} ⊆ J`, §2.2).
- **Factor source.** The paper does not state which factors it uses. The strategy
  trades Japanese ETFs, so we use Kenneth French **Japan daily** factors (Mkt-RF,
  SMB, HML, WML). These are USD/global-calendar; this measures *style co-movement*,
  not a currency-exact hedge. The qualitative conclusion (alpha survives, betas≈0,
  tiny Adj.R²) is robust to this choice. Factor regression is best-effort: if the
  French download is unavailable the core Table 2 reproduction is unaffected.
- **Costs.** The paper's tables are gross. `run_backtest.py` additionally reports
  an out-of-sample slice (prior calibrated 2010–2014, evaluated 2015–) and a
  transaction-cost sweep (R/R vs bps per unit traded weight) plus average turnover.
  See `RESULTS.md` → "Extensions beyond the paper". Headline finding: PCA_SUB is even
  stronger OOS (R/R 2.54), regularization lowers turnover, but the daily-reform book
  needs cheap execution (≲~3 bps) to stay net-positive.
```
```
