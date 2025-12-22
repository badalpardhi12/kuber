"""Universe selection based on liquidity, volatility, momentum, and fundamentals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import pandas as pd
import logging

from kuber.config import UniverseConfig
from kuber.data.base import MarketDataProvider
from kuber.data.models import Fundamentals, MarketSnapshot
from kuber.signals.fundamentals import score_fundamentals
from kuber.utils import chunked

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class UniverseSelection:
    symbols: list[str]
    snapshots: list[MarketSnapshot]
    scores: pd.DataFrame


def _normalize(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)


class UniverseSelector:
    def __init__(self, provider: MarketDataProvider, config: UniverseConfig) -> None:
        self.provider = provider
        self.config = config

    def select(self, as_of: datetime, base_universe: Iterable[str] | None = None) -> UniverseSelection:
        if base_universe is None:
            base_universe = self.provider.list_active_symbols()
        base_list = list(base_universe)
        if not base_list:
            raise ValueError("No symbols available for universe selection")
        logger.info("Universe selection starting with %s symbols.", len(base_list))

        lookback = self.config.momentum_lookback_days
        start = as_of - timedelta(days=lookback)

        frames = []
        fundamentals_map: dict[str, Fundamentals] = {}
        for batch in chunked(base_list, 200):
            bars = self.provider.get_bars(
                batch,
                start=start,
                end=as_of,
                timeframe="1Day",
                adjusted=True,
            )
            if bars.empty:
                continue
            frames.append(bars)
            fundamentals_map.update(self.provider.get_fundamentals(batch))
        if not frames:
            raise ValueError("No bars returned for universe selection")

        data = pd.concat(frames)
        logger.info("Universe selection bar rows: %s", len(data))
        snapshots: list[MarketSnapshot] = []
        metrics = []

        for symbol, symbol_df in data.groupby(level=0):
            symbol_df = symbol_df.sort_index(level=1)
            closes = symbol_df["close"].astype(float)
            volumes = symbol_df["volume"].astype(float)
            if closes.empty:
                continue
            last_price = float(closes.iloc[-1])
            dollar_volume = float((closes * volumes).rolling(20).mean().iloc[-1])
            returns = closes.pct_change().dropna()
            volatility = float(returns.std() * np.sqrt(252)) if len(returns) > 1 else 0.0
            momentum = float(closes.iloc[-1] / closes.iloc[0] - 1.0)
            fundamentals = fundamentals_map.get(symbol, Fundamentals(symbol=symbol))
            fundamentals_score = score_fundamentals(fundamentals)
            snapshots.append(
                MarketSnapshot(
                    symbol=symbol,
                    last_price=last_price,
                    dollar_volume=dollar_volume,
                    volatility=volatility,
                    momentum=momentum,
                    fundamentals_score=fundamentals_score,
                )
            )
            metrics.append(
                {
                    "symbol": symbol,
                    "price": last_price,
                    "dollar_volume": dollar_volume,
                    "volatility": volatility,
                    "momentum": momentum,
                    "fundamentals": fundamentals_score,
                }
            )

        df = pd.DataFrame(metrics).set_index("symbol")
        df = df[df["price"] >= self.config.min_price]
        df = df[df["dollar_volume"] >= self.config.min_dollar_volume]
        if df.empty:
            raise ValueError("Universe filters are too strict; no symbols remain")
        logger.info("Universe symbols after filters: %s", len(df))

        df["momentum_score"] = _normalize(df["momentum"])
        df["liquidity_score"] = _normalize(df["dollar_volume"])
        df["volatility_score"] = _normalize(df["volatility"].rank(ascending=False))
        df["fundamental_score"] = _normalize(df["fundamentals"])

        df["composite_score"] = (
            df["fundamental_score"] * self.config.fundamental_weight
            + df["momentum_score"] * self.config.momentum_weight
            + df["liquidity_score"] * self.config.liquidity_weight
            + df["volatility_score"] * self.config.volatility_weight
        )

        df = df.sort_values("composite_score", ascending=False)
        selected = df.head(self.config.max_symbols).index.tolist()
        logger.info("Universe selection complete: %s symbols.", len(selected))
        snapshot_map = {s.symbol: s for s in snapshots}
        selected_snapshots = [snapshot_map[symbol] for symbol in selected if symbol in snapshot_map]

        return UniverseSelection(symbols=selected, snapshots=selected_snapshots, scores=df)
