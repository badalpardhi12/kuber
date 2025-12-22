"""Sentiment analysis helpers for news signals."""

from __future__ import annotations

from dataclasses import dataclass

from kuber.data.models import NewsItem

POSITIVE_WORDS = {
    "beat",
    "beats",
    "bullish",
    "strong",
    "upgrade",
    "surge",
    "growth",
    "record",
    "profit",
    "optimistic",
    "outperform",
}

NEGATIVE_WORDS = {
    "miss",
    "misses",
    "bearish",
    "weak",
    "downgrade",
    "slump",
    "loss",
    "decline",
    "warning",
    "lawsuit",
    "fraud",
}


@dataclass(frozen=True)
class SentimentScore:
    score: float
    confidence: float


def _tokenize(text: str) -> list[str]:
    return [token.strip(".,;:!?()[]\"").lower() for token in text.split() if token]


def score_news_item(item: NewsItem) -> SentimentScore:
    text = f"{item.headline} {item.summary or ''}".strip()
    if not text:
        return SentimentScore(score=0.0, confidence=0.0)
    tokens = _tokenize(text)
    if not tokens:
        return SentimentScore(score=0.0, confidence=0.0)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return SentimentScore(score=0.0, confidence=0.1)
    score = (pos - neg) / total
    confidence = min(1.0, total / max(5, len(tokens)))
    return SentimentScore(score=score, confidence=confidence)


def aggregate_sentiment(items: list[NewsItem]) -> SentimentScore:
    if not items:
        return SentimentScore(score=0.0, confidence=0.0)
    scores = [score_news_item(item) for item in items]
    weighted = [s.score * s.confidence for s in scores]
    total_conf = sum(s.confidence for s in scores)
    if total_conf == 0:
        return SentimentScore(score=0.0, confidence=0.0)
    return SentimentScore(score=sum(weighted) / total_conf, confidence=min(1.0, total_conf / len(items)))
