"""Alpaca data provider implementation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import pandas as pd

from alpaca.data.enums import Adjustment, DataFeed, OptionsFeed
from alpaca.data.historical import NewsClient, OptionHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import (
    NewsRequest,
    OptionChainRequest,
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetClass, AssetExchange, AssetStatus
from alpaca.trading.requests import GetAssetsRequest

from kuber.config import AlpacaConfig
from kuber.data.base import MarketDataProvider
from kuber.data.models import NewsItem, OptionChain, OptionContract, Quote, Fundamentals


@dataclass(frozen=True)
class _ParsedOptionSymbol:
    underlying: str
    expiration: datetime.date
    contract_type: str
    strike: float


def _parse_timeframe(timeframe: str) -> TimeFrame:
    lower = timeframe.strip().lower()
    if lower.endswith("min"):
        value = int(lower.replace("min", ""))
        return TimeFrame(value, TimeFrameUnit.Minute)
    if lower.endswith("hour"):
        value = int(lower.replace("hour", ""))
        return TimeFrame(value, TimeFrameUnit.Hour)
    if lower.endswith("day"):
        value = int(lower.replace("day", ""))
        return TimeFrame(value, TimeFrameUnit.Day)
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def _parse_occ_symbol(symbol: str) -> _ParsedOptionSymbol:
    tail = symbol[-15:]
    root = symbol[:-15].strip()
    expiry = datetime.strptime(tail[:6], "%y%m%d").date()
    contract_type = "call" if tail[6] == "C" else "put"
    strike = int(tail[7:]) / 1000.0
    return _ParsedOptionSymbol(underlying=root, expiration=expiry, contract_type=contract_type, strike=strike)


def _feed_from_string(value: str | None) -> DataFeed | None:
    if not value:
        return None
    try:
        return DataFeed(value)
    except ValueError:
        return None


def _options_feed_from_string(value: str | None) -> OptionsFeed | None:
    if not value:
        return None
    try:
        return OptionsFeed(value)
    except ValueError:
        return None


class AlpacaProvider(MarketDataProvider):
    name = "alpaca"

    def __init__(self, config: AlpacaConfig) -> None:
        api_key = config.api_key.get_secret_value() if config.api_key else None
        secret_key = config.secret_key.get_secret_value() if config.secret_key else None
        self.data_client = StockHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
            url_override=config.data_url,
            raw_data=False,
        )
        self.news_client = NewsClient(
            api_key=api_key,
            secret_key=secret_key,
            url_override=config.news_url,
            raw_data=False,
        )
        self.options_client = OptionHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
            url_override=config.data_url,
            raw_data=False,
        )
        self.trading_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=config.paper,
            url_override=config.trading_url,
        )
        self.data_feed = _feed_from_string(config.data_feed)
        self.options_feed = _options_feed_from_string(config.options_feed)

    def get_bars(
        self,
        symbols: Iterable[str],
        start: datetime,
        end: datetime,
        timeframe: str,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        request = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            start=start,
            end=end,
            timeframe=_parse_timeframe(timeframe),
            adjustment=Adjustment.ALL if adjusted else Adjustment.RAW,
            feed=self.data_feed,
        )
        barset = self.data_client.get_stock_bars(request)
        return barset.df

    def get_latest_quotes(self, symbols: Iterable[str]) -> dict[str, Quote]:
        request = StockLatestQuoteRequest(symbol_or_symbols=list(symbols), feed=self.data_feed)
        quotes = self.data_client.get_stock_latest_quote(request)
        result: dict[str, Quote] = {}
        for symbol, quote in quotes.items():
            result[symbol] = Quote(
                symbol=quote.symbol,
                timestamp=quote.timestamp,
                bid_price=quote.bid_price,
                ask_price=quote.ask_price,
                bid_size=quote.bid_size,
                ask_size=quote.ask_size,
            )
        return result

    def get_news(self, symbols: Iterable[str], start: datetime, end: datetime) -> list[NewsItem]:
        request = NewsRequest(
            start=start,
            end=end,
            symbols=",".join(symbols),
            sort="desc",
            limit=50,
            include_content=True,
        )
        news = self.news_client.get_news(request)
        if hasattr(news, "df"):
            df = news.df.reset_index()
            items: list[NewsItem] = []
            for _, row in df.iterrows():
                items.append(
                    NewsItem(
                        id=str(row.get("id")),
                        headline=str(row.get("headline")),
                        summary=row.get("summary"),
                        source=row.get("source"),
                        created_at=row.get("created_at"),
                        symbols=tuple(row.get("symbols") or []),
                    )
                )
            return items
        return []

    def get_option_chain(self, symbol: str) -> OptionChain:
        request = OptionChainRequest(underlying_symbol=symbol, feed=self.options_feed)
        chain = self.options_client.get_option_chain(request)
        contracts: list[OptionContract] = []
        for option_symbol, snapshot in chain.items():
            parsed = _parse_occ_symbol(option_symbol)
            latest_quote = snapshot.latest_quote
            latest_trade = snapshot.latest_trade
            contracts.append(
                OptionContract(
                    symbol=option_symbol,
                    underlying_symbol=parsed.underlying,
                    contract_type=parsed.contract_type,
                    strike_price=parsed.strike,
                    expiration=parsed.expiration,
                    bid=latest_quote.bid_price if latest_quote else None,
                    ask=latest_quote.ask_price if latest_quote else None,
                    last=latest_trade.price if latest_trade else None,
                    implied_volatility=snapshot.implied_volatility,
                )
            )
        return OptionChain(underlying_symbol=symbol, contracts=tuple(contracts))

    def get_fundamentals(self, symbols: Iterable[str]) -> dict[str, Fundamentals]:
        return {symbol: Fundamentals(symbol=symbol) for symbol in symbols}

    def list_active_symbols(self) -> list[str]:
        request = GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
        assets = self.trading_client.get_all_assets(request)
        allowed_exchanges = {
            AssetExchange.NYSE,
            AssetExchange.NASDAQ,
            AssetExchange.AMEX,
            AssetExchange.NYSEARCA,
            AssetExchange.ARCA,
            AssetExchange.BATS,
        }

        def is_common_symbol(symbol: str) -> bool:
            if "." in symbol:
                base, suffix = symbol.split(".", 1)
                if suffix in {"A", "B"} and base.isalpha() and base.isupper() and 1 <= len(base) <= 5:
                    return True
                return False
            return symbol.isalpha() and symbol.isupper() and 1 <= len(symbol) <= 5

        return [
            asset.symbol
            for asset in assets
            if asset.tradable
            and asset.exchange in allowed_exchanges
            and is_common_symbol(asset.symbol)
        ]
