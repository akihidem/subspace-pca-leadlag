import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd, yfinance as yf
from leadlag.config import DEFAULT
from leadlag.data import _cache_path, CACHE_DIR

CACHE_DIR.mkdir(parents=True, exist_ok=True)
todo = [t for t in DEFAULT.all_tickers if not _cache_path(t, DEFAULT.start, DEFAULT.end).exists()]
print(f"to fetch: {len(todo)} -> {todo}", flush=True)

def save(tk, df):
    df = df[["Open","High","Low","Close","Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df.to_parquet(_cache_path(tk, DEFAULT.start, DEFAULT.end))

if todo:
    data = yf.download(todo, start=DEFAULT.start, end=DEFAULT.end, interval="1d",
                       auto_adjust=True, progress=False, threads=True, group_by="ticker")
    got = []
    for tk in todo:
        try:
            sub = data[tk].dropna(how="all") if isinstance(data.columns, pd.MultiIndex) else data
            if sub is None or len(sub)==0 or sub["Close"].dropna().empty:
                print(f"EMPTY {tk}", flush=True); continue
            save(tk, sub); got.append(tk)
        except Exception as e:
            print(f"ERR {tk}: {type(e).__name__} {e}", flush=True)
    print(f"batch saved: {len(got)}", flush=True)

# retry stragglers individually
missing = [t for t in DEFAULT.all_tickers if not _cache_path(t, DEFAULT.start, DEFAULT.end).exists()]
for tk in missing:
    for a in range(3):
        try:
            df = yf.download(tk, start=DEFAULT.start, end=DEFAULT.end, interval="1d",
                             auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns=[c[0] for c in df.columns]
            if len(df): save(tk, df); print(f"retry-ok {tk}", flush=True); break
        except Exception as e:
            print(f"retry{a} {tk}: {e}", flush=True); time.sleep(5)

final = [t for t in DEFAULT.all_tickers if _cache_path(t, DEFAULT.start, DEFAULT.end).exists()]
print(f"\nDONE cached={len(final)}/28 missing={[t for t in DEFAULT.all_tickers if t not in final]}", flush=True)
