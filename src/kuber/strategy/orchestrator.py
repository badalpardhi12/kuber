"""Strategy orchestration across long-term and short-term components."""

from __future__ import annotations

from datetime import datetime
import logging
from typing import Callable, Optional

import pandas as pd

from kuber.data.models import Fundamentals, OptionChain
from kuber.config import RiskConfig, StrategyConfig
from kuber.execution.orders import OrderRequest
from kuber.portfolio.models import Portfolio
from kuber.risk.position_sizing import size_by_risk
from kuber.signals.engine import SignalEngine
from kuber.signals.models import SignalBundle
from kuber.signals.volatility import atr
from kuber.strategy.models import StrategyDecision
from kuber.strategy.options import OptionSelector

logger = logging.getLogger(__name__)

class StrategyOrchestrator:
    def __init__(
        self,
        strategy_cfg: StrategyConfig,
        risk_cfg: RiskConfig,
        allow_short: bool = True,
        allow_options: bool = True,
    ) -> None:
        self.strategy_cfg = strategy_cfg
        self.risk_cfg = risk_cfg
        self.allow_short = allow_short
        self.allow_options = allow_options
        self.signal_engine = SignalEngine()
        self.option_selector = OptionSelector(
            min_dte=strategy_cfg.option_min_dte,
            max_dte=strategy_cfg.option_max_dte,
            max_spread_pct=strategy_cfg.option_max_spread_pct,
            moneyness=strategy_cfg.option_moneyness,
        )

    def _compute_signals(
        self,
        bars: pd.DataFrame,
        news_map: dict[str, list],
        fundamentals_map: dict,
        as_of: datetime,
    ) -> list[SignalBundle]:
        signals: list[SignalBundle] = []
        for symbol, symbol_df in bars.groupby(level=0):
            closes = symbol_df["close"].astype(float)
            news = news_map.get(symbol, [])
            fundamentals = fundamentals_map.get(symbol) or Fundamentals(symbol=symbol)
            signals.append(
                self.signal_engine.generate(
                    symbol=symbol,
                    closes=closes,
                    news=news,
                    fundamentals=fundamentals,
                    as_of=as_of,
                )
            )
        return signals

    def generate_orders(
        self,
        bars: pd.DataFrame,
        news_map: dict[str, list],
        fundamentals_map: dict,
        portfolio: Portfolio,
        as_of: datetime,
        option_chain_provider: Optional[Callable[[str], OptionChain]] = None,
    ) -> StrategyDecision:
        if bars.empty:
            logger.warning("No bars available for %s.", as_of.date())
            return StrategyDecision(orders=tuple(), notes="No bars", top_signals=tuple(), signal_map={})
        signals = self._compute_signals(bars, news_map, fundamentals_map, as_of)
        if not signals:
            logger.warning("No signals generated for %s.", as_of.date())
            return StrategyDecision(orders=tuple(), notes="No signals", top_signals=tuple(), signal_map={})

        signals_sorted = sorted(signals, key=lambda s: s.composite, reverse=True)
        top_signals = tuple(signals_sorted[: self.strategy_cfg.top_signal_count])
        signal_map = {signal.symbol: signal.composite for signal in signals}
        long_candidates = [s for s in signals_sorted if s.composite >= self.strategy_cfg.min_signal_score]
        short_candidates = []
        if self.allow_short:
            short_candidates = [s for s in signals_sorted if s.composite <= -self.strategy_cfg.min_signal_score]
        logger.info(
            "Signals: total=%s long=%s short=%s",
            len(signals),
            len(long_candidates),
            len(short_candidates),
        )

        latest_prices = (
            bars.groupby(level=0)["close"]
            .last()
            .astype(float)
            .to_dict()
        )
        equity = portfolio.total_value(latest_prices)
        if equity <= 0:
            logger.warning("Equity is non-positive; skipping orders.")
            return StrategyDecision(
                orders=tuple(), notes="Equity non-positive", top_signals=top_signals, signal_map=signal_map
            )
        long_budget = max(0.0, equity * self.strategy_cfg.long_term_allocation)
        short_budget = max(0.0, equity * self.strategy_cfg.short_term_allocation)
        logger.info("Mark-to-market equity: %.2f", equity)

        orders: list[OrderRequest] = []

        long_targets = long_candidates[: self.strategy_cfg.max_core_positions]
        if long_targets:
            target_weight = 1.0 / len(long_targets)
            for signal in long_targets:
                symbol_df = bars.loc[signal.symbol]
                last_price = float(symbol_df["close"].iloc[-1])
                target_value = long_budget * target_weight
                target_qty = target_value / last_price
                current = portfolio.positions.get(signal.symbol)
                current_qty = current.qty if current else 0.0
                delta_qty = target_qty - current_qty
                if abs(delta_qty) < 1e-6:
                    continue
                side = "buy" if delta_qty > 0 else "sell"
                orders.append(
                    OrderRequest(
                        symbol=signal.symbol,
                        qty=abs(delta_qty),
                        side=side,
                        order_type="market",
                        time_in_force="day",
                        strategy_tag="core",
                        signal_score=signal.composite,
                    )
                )

        core_symbols = {s.symbol for s in long_targets}
        tactical_candidates = [
            s
            for s in signals_sorted
            if abs(s.composite) >= self.strategy_cfg.min_signal_score and s.symbol not in core_symbols
        ]
        tactical_targets = tactical_candidates[: self.strategy_cfg.max_short_positions]

        for signal in tactical_targets:
            symbol_df = bars.loc[signal.symbol]
            last_price = float(symbol_df["close"].iloc[-1])
            direction = "bull" if signal.composite > 0 else "bear"
            use_options = (
                self.allow_options
                and self.strategy_cfg.options_enabled
                and option_chain_provider is not None
                and (
                    (direction == "bull" and self.strategy_cfg.option_use_for_bullish)
                    or (direction == "bear" and self.strategy_cfg.option_use_for_bearish)
                )
            )

            if use_options:
                selection = None
                try:
                    chain = option_chain_provider(signal.symbol)
                    selection = self.option_selector.select(chain, last_price, direction)
                except Exception:
                    logger.exception("Option chain lookup failed for %s", signal.symbol)
                if selection is not None:
                    max_risk = equity * self.strategy_cfg.option_trade_risk_pct
                    contract_cost = selection.mid_price * 100.0
                    qty = int(max_risk / contract_cost) if contract_cost > 0 else 0
                    if qty <= 0:
                        continue
                    orders.append(
                        OrderRequest(
                            symbol=selection.contract.symbol,
                            qty=qty,
                            side="buy",
                            order_type="limit",
                            time_in_force="day",
                            limit_price=round(selection.mid_price, 2),
                            asset_class="option",
                            strategy_tag="tactical_option",
                            signal_score=signal.composite,
                            underlying_symbol=signal.symbol,
                        )
                    )
                    continue

            highs = symbol_df["high"].astype(float)
            lows = symbol_df["low"].astype(float)
            closes = symbol_df["close"].astype(float)
            stop_distance = atr(highs, lows, closes).iloc[-1] * self.risk_cfg.min_stop_atr_multiple
            if direction == "bull":
                stop_price = float(last_price - stop_distance)
                qty = size_by_risk(
                    equity=short_budget,
                    risk_pct=self.risk_cfg.max_trade_risk_pct,
                    entry_price=last_price,
                    stop_price=stop_price,
                    max_position_pct=self.risk_cfg.max_position_pct,
                )
                if qty <= 0:
                    continue
                orders.append(
                    OrderRequest(
                        symbol=signal.symbol,
                        qty=qty,
                        side="buy",
                        order_type="market",
                        time_in_force="day",
                        stop_loss=stop_price,
                        strategy_tag="tactical_long",
                        signal_score=signal.composite,
                    )
                )
            else:
                if not self.allow_short:
                    continue
                stop_price = float(last_price + stop_distance)
                qty = size_by_risk(
                    equity=short_budget,
                    risk_pct=self.risk_cfg.max_trade_risk_pct,
                    entry_price=last_price,
                    stop_price=stop_price,
                    max_position_pct=self.risk_cfg.max_position_pct,
                )
                if qty <= 0:
                    continue
                orders.append(
                    OrderRequest(
                        symbol=signal.symbol,
                        qty=qty,
                        side="sell",
                        order_type="market",
                        time_in_force="day",
                        stop_loss=stop_price,
                        strategy_tag="tactical_short",
                        signal_score=signal.composite,
                    )
                )

        logger.info("Generated %s orders.", len(orders))
        return StrategyDecision(
            orders=tuple(orders), notes="Generated orders", top_signals=top_signals, signal_map=signal_map
        )
