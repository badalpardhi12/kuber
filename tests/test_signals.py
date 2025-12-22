import pandas as pd

from kuber.signals.technicals import rsi


def test_rsi_high_for_strong_uptrend():
    series = pd.Series(range(1, 40))
    value = rsi(series).iloc[-1]
    assert value > 70
