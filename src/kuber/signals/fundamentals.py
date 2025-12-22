"""Fundamental scoring utilities."""

from __future__ import annotations

from kuber.data.models import Fundamentals


def score_fundamentals(fundamentals: Fundamentals) -> float:
    score = 0.5
    weight = 0.0

    if fundamentals.pe_ratio is not None:
        pe = fundamentals.pe_ratio
        score += 0.2 if 0 < pe < 25 else -0.1
        weight += 0.2
    if fundamentals.revenue_growth is not None:
        growth = fundamentals.revenue_growth
        score += 0.2 if growth > 0.05 else -0.1
        weight += 0.2
    if fundamentals.debt_to_equity is not None:
        dte = fundamentals.debt_to_equity
        score += 0.1 if dte < 1.5 else -0.05
        weight += 0.1
    if fundamentals.profit_margin is not None:
        margin = fundamentals.profit_margin
        score += 0.1 if margin > 0.1 else -0.05
        weight += 0.1

    if weight == 0.0:
        return 0.5
    return max(0.0, min(1.0, score))
