import pandas as pd

from crypto_app.strategy import backtest_all


def test_backtest_runs():
    idx = pd.date_range("2023-01-01", periods=10, freq="D")
    df = pd.DataFrame(
        {
            "open": range(10, 20),
            "high": range(11, 21),
            "low": range(9, 19),
            "close": range(10, 20),
        },
        index=idx,
    )
    data = {"btc": df}
    result = backtest_all(data, capital=100, tx_cost=0.0, freq="D", rsi_bounds=(0, 100))
    assert result.equity.iloc[-1] > 0
    assert "retorno_total" in result.metrics
