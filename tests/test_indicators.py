import pandas as pd

from crypto_app.indicators import add_indicators, compute_rsi


def test_rsi_constant_zero():
    s = pd.Series([1, 1, 1, 1])
    rsi = compute_rsi(s, period=2)
    assert (rsi <= 1e-6).all()


def test_indicators_columns():
    df = pd.DataFrame({"close": [1, 2, 3, 4]})
    out = add_indicators(df, short=2, long=3, rsi_period=2)
    for col in ["ma_short", "ma_long", "rsi", "ret", "drawdown"]:
        assert col in out.columns
