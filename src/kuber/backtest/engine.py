"""Backtesting engine for Kuber strategies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging

import pandas as pd

from kuber.backtest.metrics import summarize
from kuber.config import BacktestConfig, ExecutionConfig, RiskConfig
from kuber.data.base import MarketDataProvider
from kuber.execution.orders import OrderRequest
from kuber.portfolio.models import Portfolio
from kuber.strategy.orchestrator import StrategyOrchestrator

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.Series
    orders: tuple[OrderRequest, ...]
    metrics: dict[str, float]


class BacktestEngine:
    def __init__(
        self,
        provider: MarketDataProvider,
        orchestrator: StrategyOrchestrator,
        config: BacktestConfig,
        risk_config: RiskConfig,
        execution_config: ExecutionConfig,
    ) -> None:
        self.provider = provider
        self.orchestrator = orchestrator
        self.config = config
        self.risk_config = risk_config
        self.execution_config = execution_config

    def _mark_to_market(self, portfolio: Portfolio, prices: dict[str, float]) -> float:
        return portfolio.total_value(prices)

    def _exposure(self, portfolio: Portfolio, prices: dict[str, float]) -> float:
        exposure = 0.0
        for symbol, position in portfolio.positions.items():
            price = prices.get(symbol, position.avg_price)
            exposure += abs(position.qty * price)
        return exposure

    def _cap_order_qty(
        self,
        portfolio: Portfolio,
        order: OrderRequest,
        last_price: float,
        prices: dict[str, float],
    ) -> float:
        equity = self._mark_to_market(portfolio, prices)
        if equity <= 0:
            return 0.0
        price = last_price
        slippage = self.execution_config.slippage_bps / 10000.0
        price *= (1 + slippage) if order.side == "buy" else (1 - slippage)
        commission = self.execution_config.commission_bps / 10000.0

        max_position_value = equity * self.risk_config.max_position_pct
        max_position_qty = max_position_value / price if price > 0 else 0.0

        if order.side == "buy":
            max_cash_qty = portfolio.cash / (price * (1 + commission)) if price > 0 else 0.0
            qty_cap = min(max_cash_qty, max_position_qty)
        else:
            if not self.execution_config.allow_short:
                return 0.0
            exposure = self._exposure(portfolio, prices)
            max_exposure = equity * self.risk_config.max_portfolio_leverage
            remaining = max(0.0, max_exposure - exposure)
            max_leverage_qty = remaining / price if price > 0 else 0.0
            qty_cap = min(max_leverage_qty, max_position_qty)

        return max(0.0, min(order.qty, qty_cap))

    def run(self, symbols: list[str]) -> BacktestResult:
        start = datetime.fromisoformat(self.config.start)
        end = datetime.fromisoformat(self.config.end)
        logger.info("Backtest range: %s -> %s", start.date(), end.date())
        bars = self.provider.get_bars(symbols, start=start, end=end, timeframe="1Day", adjusted=True)
        if bars.empty:
            raise ValueError("No bars returned for backtest")
        bars = bars.sort_index()
        logger.info("Backtest bar rows: %s", len(bars))

        portfolio = Portfolio(cash=self.config.initial_equity)
        orders: list[OrderRequest] = []
        equity_points: list[tuple[datetime, float]] = []

        timestamps = sorted(set(idx[1] for idx in bars.index))
        logger.info("Backtest timestamps: %s", len(timestamps))
        for i, ts in enumerate(timestamps):
            if i % self.config.rebalance_frequency_days != 0:
                continue
            window = bars.loc[(slice(None), slice(None, ts)), :]
            prices = {
                symbol: float(window.loc[symbol]["close"].iloc[-1])
                for symbol in symbols
                if symbol in window.index.get_level_values(0)
            }
            fundamentals = self.provider.get_fundamentals(symbols)
            decision = self.orchestrator.generate_orders(
                bars=window,
                news_map={},
                fundamentals_map=fundamentals,
                portfolio=portfolio,
                as_of=ts,
            )
            for order in decision.orders:
                last_price = prices.get(order.symbol)
                if last_price is None:
                    continue
                capped_qty = self._cap_order_qty(portfolio, order, last_price, prices)
                if capped_qty <= 0:
                    continue
                slippage = self.execution_config.slippage_bps / 10000.0
                execution_price = last_price * (1 + slippage) if order.side == "buy" else last_price * (1 - slippage)
                signed_qty = capped_qty if order.side == "buy" else -capped_qty
                portfolio.apply_fill(order.symbol, signed_qty, execution_price)
                commission = self.execution_config.commission_bps / 10000.0
                portfolio.cash -= abs(signed_qty * execution_price) * commission
                orders.append(order.__class__(**{**order.__dict__, "qty": capped_qty}))
            equity = portfolio.total_value(prices)
            equity_points.append((ts, equity))

        equity_series = pd.Series(
            [value for _, value in equity_points],
            index=pd.to_datetime([ts for ts, _ in equity_points]),
            name="equity",
        )
        metrics = summarize(equity_series) if not equity_series.empty else {}
        logger.info("Backtest orders: %s equity points: %s", len(orders), len(equity_series))
        return BacktestResult(equity_curve=equity_series, orders=tuple(orders), metrics=metrics)
