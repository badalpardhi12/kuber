"""Backtest performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    if returns.empty:
        return 0.0
    excess = returns - risk_free_rate / 252
    std = returns.std()
    if std == 0:
        return 0.0
    return float((excess.mean() / std) * np.sqrt(252))


def cagr(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    start = equity.iloc[0]
    end = equity.iloc[-1]
    days = (equity.index[-1] - equity.index[0]).days
    if days <= 0 or start <= 0 or end <= 0:
        return 0.0
    return float((end / start) ** (365.0 / days) - 1.0)


def summarize(equity: pd.Series) -> dict[str, float]:
    returns = equity.pct_change().dropna()
    return {
        "cagr": cagr(equity),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(equity),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) > 1 else 0.0,
    }
