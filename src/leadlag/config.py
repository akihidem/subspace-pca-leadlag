"""Universe, sector labels, and hyper-parameters from the paper (SIG-FIN-036-13).

All choices are referenced to the paper's sections so the reproduction is auditable.
The asset ordering is **U.S. block first, then Japan block** because the signal
construction splits the joint eigenvectors as ``V[:NU]`` (U.S.) / ``V[NU:]`` (Japan).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- §4.1 Investment universe -------------------------------------------------

# U.S.: Select Sector SPDR ETFs (S&P 500 -> GICS 11 sectors), order as listed.
US_TICKERS: list[str] = [
    "XLB",   # Materials
    "XLE",   # Energy
    "XLF",   # Financials
    "XLI",   # Industrials
    "XLK",   # Information Technology
    "XLP",   # Consumer Staples
    "XLU",   # Utilities
    "XLV",   # Health Care
    "XLY",   # Consumer Discretionary
    "XLC",   # Communication Services (listed 2018-06)
    "XLRE",  # Real Estate            (listed 2015-10)
]

# Japan: NEXT FUNDS TOPIX-17 sector ETFs (TOPIX-17, dividends reinvested).
JP_TICKERS: list[str] = [
    "1617.T",  # 食品 Food
    "1618.T",  # エネルギー資源 Energy resources
    "1619.T",  # 建設・資材 Construction & materials
    "1620.T",  # 素材・化学 Raw materials & chemicals
    "1621.T",  # 医薬品 Pharmaceuticals
    "1622.T",  # 自動車・輸送機 Automobiles & transport equipment
    "1623.T",  # 鉄鋼・非鉄 Steel & nonferrous metals
    "1624.T",  # 機械 Machinery
    "1625.T",  # 電機・精密 Electric appliances & precision
    "1626.T",  # 情報通信・サービスその他 IT & services
    "1627.T",  # 電力・ガス Electric power & gas
    "1628.T",  # 運輸・物流 Transportation & logistics
    "1629.T",  # 商社・卸売 Commercial & wholesale trade
    "1630.T",  # 小売 Retail trade
    "1631.T",  # 銀行 Banks
    "1632.T",  # 金融（除く銀行） Financials (ex-banks)
    "1633.T",  # 不動産 Real estate
]

# --- §3.1 / §4.1 Cyclical (+1) vs Defensive (-1) labels (others 0) ------------

# Readable Japan sector names (for the paper-trade report).
JP_NAMES: dict[str, str] = {
    "1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材",
    "1620.T": "素材・化学", "1621.T": "医薬品", "1622.T": "自動車・輸送機",
    "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密",
    "1626.T": "情報通信・サービス", "1627.T": "電力・ガス", "1628.T": "運輸・物流",
    "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
    "1632.T": "金融(除く銀行)", "1633.T": "不動産",
}

US_CYCLICAL: list[str] = ["XLB", "XLE", "XLF", "XLRE"]
US_DEFENSIVE: list[str] = ["XLK", "XLP", "XLU", "XLV"]
JP_CYCLICAL: list[str] = ["1618.T", "1625.T", "1629.T", "1631.T"]
JP_DEFENSIVE: list[str] = ["1617.T", "1621.T", "1627.T", "1630.T"]


@dataclass(frozen=True)
class Config:
    # Universe (U.S. first, then Japan)
    us_tickers: list[str] = field(default_factory=lambda: list(US_TICKERS))
    jp_tickers: list[str] = field(default_factory=lambda: list(JP_TICKERS))

    # Sample period (§4.1). 2010-01 .. 2025-12.
    start: str = "2010-01-01"
    end: str = "2025-12-31"

    # Hyper-parameters
    L: int = 60          # estimation window length (§4.3, all strategies)
    K0: int = 3          # prior subspace dimension (§3.1)
    K: int = 3           # number of retained eigenvectors (§3.2)
    lam: float = 0.9     # regularization weight λ (§3.2)
    q: float = 0.3       # tertile long/short fraction (§2.2)

    # C_full window for prior eigenvalues D0 (§4.3, PCA_SUB note).
    cfull_start: str = "2010-01-01"
    cfull_end: str = "2014-12-31"

    # Annualization. The paper text writes (27)-(29) with a factor of 12, but the
    # dependent variable is the *daily* strategy return ("被説明変数は日次戦略
    # リターン", Tables 3-4) and the reported R/R≈2.22 only reconciles with daily
    # data under sqrt(252) scaling. The "12" is a copy-paste artifact from the
    # monthly-frequency template of ref [20] (RM-CVaR). We annualize daily.
    ann_factor: int = 252

    @property
    def all_tickers(self) -> list[str]:
        return list(self.us_tickers) + list(self.jp_tickers)

    @property
    def n_us(self) -> int:
        return len(self.us_tickers)

    @property
    def n_jp(self) -> int:
        return len(self.jp_tickers)

    def cyc_def_signs(self) -> dict[str, int]:
        """+1 cyclical, -1 defensive, 0 otherwise, keyed by ticker."""
        signs = {t: 0 for t in self.all_tickers}
        for t in US_CYCLICAL + JP_CYCLICAL:
            signs[t] = +1
        for t in US_DEFENSIVE + JP_DEFENSIVE:
            signs[t] = -1
        return signs


DEFAULT = Config()
