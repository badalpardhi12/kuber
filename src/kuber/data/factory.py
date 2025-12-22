"""Provider factory for Kuber."""

from __future__ import annotations

from kuber.config import AppConfig
from kuber.data.base import MarketDataProvider, MultiSourceProvider
from kuber.data.providers.alpaca import AlpacaProvider
from kuber.data.providers.yfinance import YFinanceProvider


def _build_provider(name: str, config: AppConfig) -> MarketDataProvider:
    if name == "alpaca":
        return AlpacaProvider(config.alpaca)
    if name == "yfinance":
        return YFinanceProvider()
    raise ValueError(f"Unknown provider: {name}")


def build_provider(config: AppConfig, use_fallback: bool = True) -> MarketDataProvider:
    primary = _build_provider(config.data.primary_provider, config)
    if not use_fallback or not config.data.fallback_providers:
        return primary
    fallbacks = [_build_provider(name, config) for name in config.data.fallback_providers]
    return MultiSourceProvider(primary=primary, fallbacks=fallbacks)
