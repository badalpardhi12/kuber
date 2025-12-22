"""Market regime detection."""

from __future__ import annotations

import pandas as pd

from kuber.signals.technicals import moving_average


def market_trend_regime(series: pd.Series) -> str:
    if len(series) < 200:
        return "neutral"
    fast = moving_average(series, 50).iloc[-1]
    slow = moving_average(series, 200).iloc[-1]
    if fast > slow:
        return "bull"
    if fast < slow:
        return "bear"
    return "neutral"


def volatility_regime(series: pd.Series, window: int = 30) -> str:
    if len(series) < window:
        return "normal"
    rolling = series.rolling(window).std()
    current = rolling.iloc[-1]
    threshold = rolling.quantile(0.75)
    if current >= threshold:
        return "high"
    return "normal"
