import numpy as np
import pandas as pd

from .config import DEFAULT_LONG, DEFAULT_RSI, DEFAULT_SHORT


def compute_rsi(series: pd.Series, period: int = DEFAULT_RSI) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0)


def add_indicators(df: pd.DataFrame, short: int = DEFAULT_SHORT, long: int = DEFAULT_LONG,
                   rsi_period: int = DEFAULT_RSI) -> pd.DataFrame:
    out = df.copy()
    out["ma_short"] = out["close"].rolling(window=short, min_periods=1).mean()
    out["ma_long"] = out["close"].rolling(window=long, min_periods=1).mean()
    out["rsi"] = compute_rsi(out["close"], period=rsi_period)
    returns = out["close"].pct_change().fillna(0)
    out["ret"] = returns
    out["vol_annual"] = returns.rolling(window=30).std(ddof=0) * np.sqrt(365)
    out["cum_max"] = out["close"].cummax()
    out["drawdown"] = out["close"] / out["cum_max"] - 1
    return out


def max_drawdown(equity: pd.Series) -> float:
    rolling_max = equity.cummax()
    dd = equity / rolling_max - 1
    return dd.min()
