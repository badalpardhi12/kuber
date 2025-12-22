"""YFinance data provider as a fallback source."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import pandas as pd
import yfinance as yf

from kuber.data.base import MarketDataProvider
from kuber.data.models import Fundamentals, NewsItem, OptionChain, OptionContract, Quote


class YFinanceProvider(MarketDataProvider):
    name = "yfinance"

    def _normalize_symbol(self, symbol: str) -> str | None:
        if "." in symbol:
            base, suffix = symbol.split(".", 1)
            if suffix in {"A", "B"}:
                return f"{base}-{suffix}"
            return None
        if symbol.isalpha() and symbol.isupper() and 1 <= len(symbol) <= 5:
            return symbol
        return None

    def get_bars(
        self,
        symbols: Iterable[str],
        start: datetime,
        end: datetime,
        timeframe: str,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        interval = "1d"
        if timeframe.lower().endswith("min"):
            interval = timeframe.lower().replace("min", "m")
        elif timeframe.lower().endswith("hour"):
            interval = timeframe.lower().replace("hour", "h")
        mapping = {}
        for symbol in symbols:
            normalized = self._normalize_symbol(symbol)
            if normalized:
                mapping[symbol] = normalized
        if not mapping:
            return pd.DataFrame()
        data = yf.download(
            tickers=" ".join(mapping.values()),
            start=start,
            end=end,
            interval=interval,
            auto_adjust=adjusted,
            group_by="ticker",
            progress=False,
        )
        if isinstance(data.columns, pd.MultiIndex):
            frames = []
            reverse_map = {value: key for key, value in mapping.items()}
            for yf_symbol in data.columns.levels[0]:
                original = reverse_map.get(yf_symbol)
                if not original:
                    continue
                symbol_df = data[yf_symbol].copy()
                symbol_df["symbol"] = original
                symbol_df = symbol_df.rename(
                    columns={
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Volume": "volume",
                    }
                )
                frames.append(symbol_df)
            if not frames:
                return pd.DataFrame()
            combined = pd.concat(frames)
            combined.index.name = "timestamp"
            combined = combined.reset_index().set_index(["symbol", "timestamp"])
            return combined
        data = data.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        original_symbol = next(iter(mapping.keys()))
        data["symbol"] = original_symbol
        data.index.name = "timestamp"
        return data.reset_index().set_index(["symbol", "timestamp"])

    def get_latest_quotes(self, symbols: Iterable[str]) -> dict[str, Quote]:
        result: dict[str, Quote] = {}
        for symbol in symbols:
            normalized = self._normalize_symbol(symbol)
            if not normalized:
                continue
            ticker = yf.Ticker(normalized)
            info = ticker.fast_info or {}
            bid = info.get("bid")
            ask = info.get("ask")
            if bid is None or ask is None:
                continue
            result[symbol] = Quote(
                symbol=symbol,
                timestamp=datetime.utcnow(),
                bid_price=float(bid),
                ask_price=float(ask),
                bid_size=None,
                ask_size=None,
            )
        return result

    def get_news(self, symbols: Iterable[str], start: datetime, end: datetime) -> list[NewsItem]:
        return []

    def get_option_chain(self, symbol: str) -> OptionChain:
        return OptionChain(underlying_symbol=symbol, contracts=tuple())

    def get_fundamentals(self, symbols: Iterable[str]) -> dict[str, Fundamentals]:
        fundamentals: dict[str, Fundamentals] = {}
        for symbol in symbols:
            normalized = self._normalize_symbol(symbol)
            if not normalized:
                fundamentals[symbol] = Fundamentals(symbol=symbol)
                continue
            ticker = yf.Ticker(normalized)
            info = ticker.info or {}
            fundamentals[symbol] = Fundamentals(
                symbol=symbol,
                market_cap=info.get("marketCap"),
                pe_ratio=info.get("trailingPE"),
                eps=info.get("trailingEps"),
                revenue_growth=info.get("revenueGrowth"),
                debt_to_equity=info.get("debtToEquity"),
                profit_margin=info.get("profitMargins"),
                sector=info.get("sector"),
            )
        return fundamentals

    def list_active_symbols(self) -> list[str]:
        raise NotImplementedError("YFinance does not provide a full symbol list")
