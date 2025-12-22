"""Signal engine combining technical, sentiment, and fundamental signals."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from kuber.data.models import Fundamentals, NewsItem
from kuber.signals.fundamentals import score_fundamentals
from kuber.signals.models import SignalBundle, SignalScore
from kuber.signals.sentiment import aggregate_sentiment
from kuber.signals.technicals import bollinger_bands, macd, moving_average, rsi


class SignalEngine:
    def __init__(self) -> None:
        self.weights = {
            "trend": 0.30,
            "momentum": 0.20,
            "mean_reversion": 0.20,
            "sentiment": 0.15,
            "fundamental": 0.15,
        }

    def _trend_score(self, closes: pd.Series) -> SignalScore:
        if len(closes) < 200:
            return SignalScore("trend", 0.0, 0.0)
        fast = moving_average(closes, 20).iloc[-1]
        slow = moving_average(closes, 200).iloc[-1]
        diff = (fast - slow) / closes.iloc[-1]
        value = 1.0 if fast > slow else -1.0
        confidence = min(1.0, abs(diff) * 5)
        return SignalScore("trend", value, confidence)

    def _momentum_score(self, closes: pd.Series) -> SignalScore:
        if len(closes) < 35:
            return SignalScore("momentum", 0.0, 0.0)
        macd_line, signal_line = macd(closes)
        value = 1.0 if macd_line.iloc[-1] > signal_line.iloc[-1] else -1.0
        confidence = min(1.0, abs(macd_line.iloc[-1] - signal_line.iloc[-1]) / closes.iloc[-1] * 10)
        return SignalScore("momentum", value, confidence)

    def _mean_reversion_score(self, closes: pd.Series) -> SignalScore:
        if len(closes) < 20:
            return SignalScore("mean_reversion", 0.0, 0.0)
        rsi_series = rsi(closes)
        latest = rsi_series.iloc[-1]
        upper, lower = bollinger_bands(closes)
        value = 0.0
        if latest < 30 and closes.iloc[-1] <= lower.iloc[-1]:
            value = 1.0
        elif latest > 70 and closes.iloc[-1] >= upper.iloc[-1]:
            value = -1.0
        confidence = min(1.0, abs(latest - 50) / 50)
        return SignalScore("mean_reversion", value, confidence)

    def _sentiment_score(self, items: list[NewsItem]) -> SignalScore:
        sentiment = aggregate_sentiment(items)
        return SignalScore("sentiment", sentiment.score, sentiment.confidence)

    def _fundamental_score(self, fundamentals: Fundamentals) -> SignalScore:
        score = score_fundamentals(fundamentals)
        value = 2 * score - 1
        return SignalScore("fundamental", value, 0.6 if score != 0.5 else 0.0)

    def generate(
        self,
        symbol: str,
        closes: pd.Series,
        news: list[NewsItem],
        fundamentals: Fundamentals,
        as_of: datetime,
    ) -> SignalBundle:
        scores = [
            self._trend_score(closes),
            self._momentum_score(closes),
            self._mean_reversion_score(closes),
            self._sentiment_score(news),
            self._fundamental_score(fundamentals),
        ]
        total_weight = sum(self.weights.values())
        weighted = sum(self.weights[s.name] * s.value for s in scores) / total_weight
        return SignalBundle(symbol=symbol, timestamp=as_of, scores=tuple(scores), composite=weighted)
