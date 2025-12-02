import time
from typing import Dict, List

import pandas as pd
import requests

from .config import COIN_MAP

COINGECKO_BASE = "https://api.coingecko.com/api/v3"


class DataFetchError(Exception):
    """Erro ao buscar dados na API pública."""


def fetch_coin_ohlcv(coin_id: str, days: int = 365) -> pd.DataFrame:
    """Baixa OHLCV diário da CoinGecko."""
    url = f"{COINGECKO_BASE}/coins/{coin_id}/ohlc"
    params = {"vs_currency": "usd", "days": days}
    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code != 200:
        raise DataFetchError(f"Falha {resp.status_code} para {coin_id}: {resp.text}")
    raw = resp.json()
    if not raw:
        raise DataFetchError(f"Nenhum dado retornado para {coin_id}")
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.set_index("date").sort_index()
    df = df[["open", "high", "low", "close"]]
    return df


def fetch_many(symbols: List[str], days: int = 365, pause: float = 1.0) -> Dict[str, pd.DataFrame]:
    """Busca múltiplos ativos, respeitando rate limit com pausa opcional."""
    data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        coin_id = COIN_MAP.get(sym.lower())
        if not coin_id:
            raise ValueError(f"Moeda não suportada: {sym}")
        df = fetch_coin_ohlcv(coin_id, days=days)
        data[sym.lower()] = df
        time.sleep(pause)  # respeita rate limit público
    return data
