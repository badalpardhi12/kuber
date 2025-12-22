from datetime import datetime, timedelta

import pandas as pd

from kuber.config import UniverseConfig
from kuber.data.base import MarketDataProvider
from kuber.data.models import Fundamentals, NewsItem, OptionChain, Quote
from kuber.universe.selector import UniverseSelector


class FakeProvider(MarketDataProvider):
    name = "fake"

    def __init__(self) -> None:
        self._symbols = ["AAA", "BBB", "CCC"]

    def get_bars(self, symbols, start, end, timeframe, adjusted=True):
        dates = pd.date_range(start=start, end=end, freq="D")
        frames = []
        for symbol in symbols:
            if symbol == "AAA":
                closes = pd.Series(range(1, len(dates) + 1), index=dates)
            elif symbol == "BBB":
                closes = pd.Series([10] * len(dates), index=dates)
            else:
                closes = pd.Series(range(len(dates), 0, -1), index=dates)
            df = pd.DataFrame(
                {
                    "open": closes,
                    "high": closes + 1,
                    "low": closes - 1,
                    "close": closes,
                    "volume": 1_000_000,
                    "symbol": symbol,
                }
            )
            df.index.name = "timestamp"
            frames.append(df)
        combined = pd.concat(frames)
        return combined.reset_index().set_index(["symbol", "timestamp"])

    def get_latest_quotes(self, symbols):
        return {symbol: Quote(symbol=symbol, timestamp=datetime.utcnow(), bid_price=1, ask_price=1) for symbol in symbols}

    def get_news(self, symbols, start, end):
        return []

    def get_option_chain(self, symbol):
        return OptionChain(underlying_symbol=symbol, contracts=tuple())

    def get_fundamentals(self, symbols):
        return {symbol: Fundamentals(symbol=symbol) for symbol in symbols}

    def list_active_symbols(self):
        return list(self._symbols)


def test_universe_selects_strong_momentum():
    provider = FakeProvider()
    config = UniverseConfig(min_price=0.1, min_dollar_volume=0.0, max_symbols=1)
    selector = UniverseSelector(provider, config)
    selection = selector.select(as_of=datetime.utcnow())
    assert selection.symbols == ["AAA"]
