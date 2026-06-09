"""Factor-model risk adjustment (§4.4, Tables 3-4).

Fama-French 3-factor and Carhart 4-factor regressions of the daily strategy
returns, with Newey-West (HAC) standard errors. The proposed strategy trades
Japanese sector ETFs, so we use Kenneth French's **Japan daily** factors
(Mkt-RF, SMB, HML) and the Japan daily momentum factor (WML).

Caveat (documented, not hidden): French's Japan daily factors are USD-denominated
and dated on a global calendar; the strategy return here is a JPY Open-to-Close
return. The regression therefore measures *style co-movement*, not a currency-exact
hedge. The paper does not state its factor source; betas come out near zero and
Adj. R^2 tiny either way, so the qualitative conclusion (alpha survives) is robust
to this choice.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.environ.get("LEADLAG_CACHE", Path(__file__).resolve().parents[2] / "data" / "cache"))
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def _download_french_daily(zip_name: str) -> pd.DataFrame:
    """Download and parse a Kenneth French daily-factor CSV zip into decimals."""
    cache = CACHE_DIR / zip_name
    if cache.exists():
        raw = cache.read_bytes()
    else:
        req = urllib.request.Request(FRENCH_BASE + zip_name, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)

    zf = zipfile.ZipFile(io.BytesIO(raw))
    name = zf.namelist()[0]
    text = zf.read(name).decode("latin-1")

    rows, header = [], None
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            # Header is the first line whose first cell is empty and rest are names.
            if cells[0] == "" and len(cells) > 1 and any(c for c in cells[1:]):
                header = [c for c in cells[1:] if c]
            continue
        if cells and cells[0].isdigit() and len(cells[0]) == 8:
            vals = cells[1:1 + len(header)]
            try:
                rows.append([cells[0]] + [float(v) for v in vals])
            except ValueError:
                continue
        elif rows:
            break  # reached the annual section after the daily block

    df = pd.DataFrame(rows, columns=["Date"] + header)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    df = df.set_index("Date").astype(float) / 100.0  # percent -> decimal
    return df


def load_japan_factors() -> pd.DataFrame:
    """Japan daily factors: Mkt-RF, SMB, HML, RF, WML (decimals). Cached."""
    ff3 = _download_french_daily("Japan_3_Factors_Daily_CSV.zip")
    ff3 = ff3.rename(columns={"Mkt-RF": "MKT", "Mkt-Rf": "MKT"})
    mom = _download_french_daily("Japan_Mom_Factor_Daily_CSV.zip")
    mom = mom.rename(columns={mom.columns[0]: "WML"})
    out = ff3.join(mom[["WML"]], how="inner")
    return out


def _hac_lags(n: int) -> int:
    """Newey-West (1994) plug-in lag length floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def regress(strategy_ret: pd.Series, factors: pd.DataFrame, model: str = "FF3",
            ann: int = 252) -> dict:
    """Newey-West regression of (strategy - RF) on factors.

    model: 'FF3' -> MKT,SMB,HML ; 'CARHART' -> +WML.
    Returns alpha (%/yr), betas, t-stats, and Adj R^2.
    """
    import statsmodels.api as sm

    cols = ["MKT", "SMB", "HML"] + (["WML"] if model.upper() == "CARHART" else [])
    df = pd.concat([strategy_ret.rename("R"), factors], axis=1, join="inner").dropna()
    y = df["R"] - df["RF"]
    X = sm.add_constant(df[cols])
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": _hac_lags(len(df))})

    out = {
        "alpha_pct_yr": float(res.params["const"] * ann * 100.0),
        "alpha_t": float(res.tvalues["const"]),
        "adj_r2": float(res.rsquared_adj),
        "nobs": int(res.nobs),
    }
    for c in cols:
        out[c] = float(res.params[c])
        out[c + "_t"] = float(res.tvalues[c])
    return out


def factor_table(returns: pd.DataFrame, factors: pd.DataFrame, model: str = "FF3",
                 ann: int = 252) -> pd.DataFrame:
    recs = {col: regress(returns[col].dropna(), factors, model, ann) for col in returns.columns}
    return pd.DataFrame(recs).T
