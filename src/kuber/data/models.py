"""Data models used across providers and strategies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable


@dataclass(frozen=True)
class Bar:
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    trade_count: int | None = None


@dataclass(frozen=True)
class Quote:
    symbol: str
    timestamp: datetime
    bid_price: float
    ask_price: float
    bid_size: float | None = None
    ask_size: float | None = None


@dataclass(frozen=True)
class NewsItem:
    id: str
    headline: str
    summary: str | None
    source: str | None
    created_at: datetime
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class OptionContract:
    symbol: str
    underlying_symbol: str
    contract_type: str
    strike_price: float
    expiration: date
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    volume: int | None = None
    open_interest: int | None = None
    implied_volatility: float | None = None


@dataclass(frozen=True)
class OptionChain:
    underlying_symbol: str
    contracts: tuple[OptionContract, ...]

    def calls(self) -> tuple[OptionContract, ...]:
        return tuple(c for c in self.contracts if c.contract_type.lower() == "call")

    def puts(self) -> tuple[OptionContract, ...]:
        return tuple(c for c in self.contracts if c.contract_type.lower() == "put")


@dataclass(frozen=True)
class Fundamentals:
    symbol: str
    market_cap: float | None = None
    pe_ratio: float | None = None
    eps: float | None = None
    revenue_growth: float | None = None
    debt_to_equity: float | None = None
    profit_margin: float | None = None
    sector: str | None = None


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    last_price: float
    dollar_volume: float
    volatility: float
    momentum: float
    fundamentals_score: float


def average(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)
