"""Provider interfaces and shared utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Iterable

import pandas as pd

from kuber.data.models import NewsItem, OptionChain, Quote, Fundamentals


class ProviderUnavailable(RuntimeError):
    pass


class MarketDataProvider(ABC):
    name: str

    @abstractmethod
    def get_bars(
        self,
        symbols: Iterable[str],
        start: datetime,
        end: datetime,
        timeframe: str,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_latest_quotes(self, symbols: Iterable[str]) -> dict[str, Quote]:
        raise NotImplementedError

    @abstractmethod
    def get_news(
        self,
        symbols: Iterable[str],
        start: datetime,
        end: datetime,
    ) -> list[NewsItem]:
        raise NotImplementedError

    @abstractmethod
    def get_option_chain(self, symbol: str) -> OptionChain:
        raise NotImplementedError

    @abstractmethod
    def get_fundamentals(self, symbols: Iterable[str]) -> dict[str, Fundamentals]:
        raise NotImplementedError

    @abstractmethod
    def list_active_symbols(self) -> list[str]:
        raise NotImplementedError


class MultiSourceProvider(MarketDataProvider):
    name = "multi"

    def __init__(self, primary: MarketDataProvider, fallbacks: list[MarketDataProvider]) -> None:
        self.primary = primary
        self.fallbacks = fallbacks

    def _with_fallback(self, func_name: str, *args, **kwargs):
        providers = [self.primary] + self.fallbacks
        last_error: Exception | None = None
        for provider in providers:
            try:
                return getattr(provider, func_name)(*args, **kwargs)
            except Exception as exc:  # pragma: no cover - logged by caller
                last_error = exc
        raise ProviderUnavailable(f"All providers failed for {func_name}") from last_error

    def get_bars(self, symbols, start, end, timeframe, adjusted: bool = True):
        return self._with_fallback("get_bars", symbols, start, end, timeframe, adjusted=adjusted)

    def get_latest_quotes(self, symbols):
        return self._with_fallback("get_latest_quotes", symbols)

    def get_news(self, symbols, start, end):
        return self._with_fallback("get_news", symbols, start, end)

    def get_option_chain(self, symbol):
        return self._with_fallback("get_option_chain", symbol)

    def get_fundamentals(self, symbols):
        return self._with_fallback("get_fundamentals", symbols)

    def list_active_symbols(self):
        return self._with_fallback("list_active_symbols")
