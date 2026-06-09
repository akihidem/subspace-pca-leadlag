"""Data acquisition and return-panel construction (§2.1, §4.1).

Prices come from Yahoo Finance via ``yfinance`` with ``auto_adjust=True`` so that
splits and dividends are folded into the price series ("株式分割や分配金の影響を
調整した価格系列", §4.1). Open-to-Close returns are unaffected by the daily
adjustment factor (it scales all OHLC of a date equally); Close-to-Close returns
become dividend-adjusted total returns, as intended.

Downloaded OHLC is cached as parquet so re-runs are offline and deterministic.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, DEFAULT

CACHE_DIR = Path(os.environ.get("LEADLAG_CACHE", Path(__file__).resolve().parents[2] / "data" / "cache"))


def _cache_path(ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace(".", "_")
    return CACHE_DIR / f"{safe}__{start}__{end}.parquet"


def download_one(ticker: str, start: str, end: str, *, force: bool = False) -> pd.DataFrame:
    """Download a single ticker's adjusted OHLC, cached to parquet.

    Returns a DataFrame indexed by date with columns Open/High/Low/Close/Volume.
    """
    path = _cache_path(ticker, start, end)
    if path.exists() and not force:
        return pd.read_parquet(path)

    import yfinance as yf

    df = yf.download(
        ticker, start=start, end=end, interval="1d",
        auto_adjust=True, progress=False, threads=False, actions=False,
    )
    if df is None or len(df) == 0:
        raise RuntimeError(f"no data returned for {ticker}")
    # yfinance may return a MultiIndex column (field, ticker); flatten to field.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def download_all(cfg: Config = DEFAULT, *, force: bool = False) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for tk in cfg.all_tickers:
        out[tk] = download_one(tk, cfg.start, cfg.end, force=force)
    return out


def _field_panel(frames: dict[str, pd.DataFrame], field: str, tickers: list[str]) -> pd.DataFrame:
    cols = {tk: frames[tk][field] for tk in tickers}
    return pd.DataFrame(cols)


class Panels:
    """Aligned return panels on the common (U.S. ∩ Japan) trading calendar.

    Attributes
    ----------
    dates : DatetimeIndex
        Common trading days where *some* asset trades (union over the aligned grid).
    cc : DataFrame  (dates x all_tickers)
        Close-to-Close returns r^cc (eq. 1). NaN where price history is absent.
    oc : DataFrame  (dates x jp_tickers)
        Japan Open-to-Close returns r^oc (eq. 2).
    """

    def __init__(self, cfg: Config, open_px: pd.DataFrame, close_px: pd.DataFrame,
                 high_px: pd.DataFrame | None = None, low_px: pd.DataFrame | None = None,
                 volume: pd.DataFrame | None = None):
        self.cfg = cfg
        self.open_px = open_px
        self.close_px = close_px
        self.high_px = high_px
        self.low_px = low_px
        self.volume = volume
        # Close-to-Close on every asset (eq. 1).
        self.cc = close_px.pct_change(fill_method=None)
        # Open-to-Close on Japan only (eq. 2): Close/Open - 1.
        jp = cfg.jp_tickers
        self.oc = (close_px[jp] / open_px[jp]) - 1.0
        self.dates = self.cc.index

    @property
    def cc_us(self) -> pd.DataFrame:
        return self.cc[self.cfg.us_tickers]

    @property
    def cc_jp(self) -> pd.DataFrame:
        return self.cc[self.cfg.jp_tickers]


def build_panels(cfg: Config = DEFAULT, *, force: bool = False) -> Panels:
    """Build aligned Open/Close panels restricted to common trading days.

    "共通に観測可能な営業日のみ使用" (§4.1): keep dates on which **both** the U.S.
    and Japanese markets traded. A date qualifies if at least one mature U.S. ETF
    and one Japanese ETF have a close. We use the always-present anchors XLK (U.S.)
    and 1617.T (Japan) to define each market's trading calendar.
    """
    frames = download_all(cfg, force=force)
    close = _field_panel(frames, "Close", cfg.all_tickers).sort_index()
    open_ = _field_panel(frames, "Open", cfg.all_tickers).sort_index()
    high = _field_panel(frames, "High", cfg.all_tickers).sort_index()
    low = _field_panel(frames, "Low", cfg.all_tickers).sort_index()
    vol = _field_panel(frames, "Volume", cfg.all_tickers).sort_index()

    us_anchor, jp_anchor = "XLK", "1617.T"
    us_days = close[us_anchor].dropna().index
    jp_days = close[jp_anchor].dropna().index
    common = us_days.intersection(jp_days)

    sel = lambda df: df.loc[common].sort_index()
    return Panels(cfg, sel(open_), sel(close), sel(high), sel(low), sel(vol))
