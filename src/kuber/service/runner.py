"""Service runner for continuous trading."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from zoneinfo import ZoneInfo

from kuber.config import AppConfig
from kuber.data.factory import build_provider
from kuber.execution.alpaca import AlpacaBroker
from kuber.execution.orders import OrderRequest
from kuber.portfolio.models import Portfolio, Position
from kuber.risk.manager import RiskManager
from kuber.service.journal import Journal
from kuber.service.report import write_daily_report
from kuber.service.state import ServiceState, StateStore
from kuber.strategy.orchestrator import StrategyOrchestrator
from kuber.universe.selector import UniverseSelector
from kuber.utils import now_utc
from alpaca.trading.requests import GetCalendarRequest
from typing import Optional

logger = logging.getLogger(__name__)


class ServiceRunner:
    def __init__(self, config: AppConfig, execute: bool) -> None:
        self.config = config
        self.execute = execute
        self.provider = build_provider(config, use_fallback=False)
        self.broker = AlpacaBroker(config.alpaca)
        self.selector = UniverseSelector(self.provider, config.universe)
        self.orchestrator = StrategyOrchestrator(
            config.strategy,
            config.risk,
            allow_short=config.execution.allow_short,
            allow_options=config.execution.allow_options,
        )
        self.risk_manager = RiskManager(config.risk)
        self.state_store = StateStore(Path(config.service.state_path))
        self.journal = Journal(Path(config.service.journal_path))
        self.exchange_tz = ZoneInfo("America/New_York")
        self._last_closed_log_at: Optional[datetime] = None
        self._last_next_open: Optional[datetime] = None

    def _load_portfolio(self) -> Portfolio:
        account = self.broker.get_account()
        cash = float(account.get("cash", 0.0))
        portfolio = Portfolio(cash=cash)
        for position in self.broker.list_positions():
            qty = float(position["qty"])
            if position.get("side") == "short":
                qty = -qty
            portfolio.positions[position["symbol"]] = Position(
                symbol=position["symbol"],
                qty=qty,
                avg_price=float(position["avg_entry_price"]),
                asset_class=position.get("asset_class", "equity"),
            )
        return portfolio

    def _refresh_universe(self, now: datetime) -> list[str]:
        selection = self.selector.select(as_of=now)
        symbols = selection.symbols[: self.config.universe.max_symbols]
        state = self.state_store.load_state()
        updated = ServiceState(
            last_universe_date=now.date(),
            last_universe_time=now,
            last_signal_time=state.last_signal_time,
            last_report_date=state.last_report_date,
            symbols=symbols,
            intraday_symbols=state.intraday_symbols,
            last_warmup_date=state.last_warmup_date,
            last_cleanup_date=state.last_cleanup_date,
        )
        self.state_store.save_state(updated)
        logger.info("Universe refreshed: %s symbols.", len(symbols))
        self.journal.log_universe(now, symbols)
        return symbols

    def _should_refresh_universe(self, state: ServiceState, now: datetime) -> bool:
        if state.last_universe_date is None:
            return True
        if state.last_universe_date != now.date():
            return True
        if state.last_universe_time is None:
            return True
        delta = now - state.last_universe_time
        return delta.total_seconds() >= self.config.service.universe_refresh_minutes * 60

    def _should_run_signals(self, state: ServiceState, now: datetime) -> bool:
        if state.last_signal_time is None:
            return True
        delta = now - state.last_signal_time
        return delta.total_seconds() >= self.config.service.signal_interval_minutes * 60

    def _build_news_map(self, symbols: list[str], now: datetime) -> dict[str, list]:
        if not symbols:
            return {}
        max_symbols = min(len(symbols), self.config.data.news_max_symbols)
        news_symbols = symbols[:max_symbols]
        start = now - timedelta(days=self.config.data.news_lookback_days)
        news_items = self.provider.get_news(news_symbols, start=start, end=now)
        news_map: dict[str, list] = {symbol: [] for symbol in news_symbols}
        for item in news_items:
            for symbol in item.symbols:
                if symbol in news_map:
                    news_map[symbol].append(item)
        return news_map

    def _log_top_signals(self, top_signals) -> None:
        if not top_signals:
            return
        preview = [
            f"{signal.symbol}:{signal.composite:.2f}"
            for signal in top_signals
        ]
        logger.info("Top signals: %s", ", ".join(preview))

    def _log_account_snapshot(self) -> None:
        try:
            account = self.broker.get_account()
            positions = self.broker.list_positions()
            self.journal.log_account_snapshot(now_utc(), account, positions)
        except Exception:
            logger.exception("Failed to capture account snapshot")

    def _latest_calendar_entry(self, now: datetime):
        now_local = now.astimezone(self.exchange_tz)
        start = now_local.date() - timedelta(days=7)
        end = now_local.date()
        try:
            calendar = self.broker.client.get_calendar(
                GetCalendarRequest(start=start, end=end)
            )
        except Exception:
            logger.exception("Failed to fetch trading calendar")
            return None
        if not calendar:
            return None
        calendar_sorted = sorted(calendar, key=lambda c: c.date)
        return calendar_sorted[-1]

    def _calendar_datetime(self, trading_date: date, value) -> datetime:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=self.exchange_tz)
            return value.astimezone(self.exchange_tz)
        time_str = str(value)
        hour, minute = time_str.split(":")
        return datetime(
            trading_date.year,
            trading_date.month,
            trading_date.day,
            int(hour),
            int(minute),
            tzinfo=self.exchange_tz,
        )

    def _maybe_run_warmup(self, clock, now: datetime) -> None:
        if self.config.service.warmup_before_open_minutes <= 0:
            return
        next_open = clock.next_open
        if now >= next_open:
            return
        if (next_open - now).total_seconds() > self.config.service.warmup_before_open_minutes * 60:
            return
        state = self.state_store.load_state()
        warmup_date = next_open.astimezone(self.exchange_tz).date()
        if state.last_warmup_date == warmup_date:
            return
        logger.info("Running pre-market warmup for %s", warmup_date)
        symbols = state.symbols or self._refresh_universe(now)
        self._run_signal_cycle(symbols, now, execute=False, run_type="warmup")
        updated = ServiceState(
            last_universe_date=state.last_universe_date,
            last_universe_time=state.last_universe_time,
            last_signal_time=state.last_signal_time,
            last_report_date=state.last_report_date,
            symbols=symbols,
            intraday_symbols=state.intraday_symbols,
            last_warmup_date=warmup_date,
            last_cleanup_date=state.last_cleanup_date,
        )
        self.state_store.save_state(updated)

    def _maybe_post_close_cleanup(self, now: datetime) -> None:
        if self.config.service.post_close_cleanup_minutes <= 0:
            return
        state = self.state_store.load_state()
        entry = self._latest_calendar_entry(now)
        if entry is None:
            return
        close_dt = self._calendar_datetime(entry.date, entry.close)
        now_local = now.astimezone(self.exchange_tz)
        if now_local <= close_dt:
            return
        if (now_local - close_dt).total_seconds() > self.config.service.post_close_cleanup_minutes * 60:
            return
        if state.last_cleanup_date == entry.date:
            return
        logger.info("Running post-close cleanup for %s", entry.date)
        self._log_account_snapshot()
        self._maybe_write_report(now)
        updated = ServiceState(
            last_universe_date=state.last_universe_date,
            last_universe_time=state.last_universe_time,
            last_signal_time=state.last_signal_time,
            last_report_date=now.date(),
            symbols=state.symbols,
            intraday_symbols=state.intraday_symbols,
            last_warmup_date=state.last_warmup_date,
            last_cleanup_date=entry.date,
        )
        self.state_store.save_state(updated)

    def _should_close_intraday(self, clock, now: datetime) -> bool:
        if not self.config.service.auto_close_intraday:
            return False
        if not clock.is_open:
            return False
        close_delta = clock.next_close - now
        return close_delta.total_seconds() <= self.config.service.close_positions_before_close_minutes * 60

    def _close_intraday_positions(self) -> None:
        state = self.state_store.load_state()
        tactical_symbols = set(state.intraday_symbols)
        if not tactical_symbols:
            return
        positions = self.broker.list_positions()
        to_close: list[str] = []
        for position in positions:
            symbol = position.get("symbol")
            if symbol in tactical_symbols:
                to_close.append(symbol)
        if not to_close:
            return
        for symbol in to_close:
            side = "buy"
            qty = 0.0
            for position in positions:
                if position.get("symbol") == symbol:
                    qty = float(position.get("qty", 0.0))
                    side = "buy" if position.get("side") == "short" else "sell"
                    break
            if qty <= 0:
                continue
            order = OrderRequest(symbol=symbol, qty=qty, side=side, order_type="market", time_in_force="day")
            self.broker.submit_order(order)
        self.journal.log_close(now_utc(), to_close)
        updated = ServiceState(
            last_universe_date=state.last_universe_date,
            last_universe_time=state.last_universe_time,
            last_signal_time=state.last_signal_time,
            last_report_date=state.last_report_date,
            symbols=state.symbols,
            intraday_symbols=[],
            last_warmup_date=state.last_warmup_date,
            last_cleanup_date=state.last_cleanup_date,
        )
        self.state_store.save_state(updated)

    def _maybe_write_report(self, now: datetime) -> None:
        state = self.state_store.load_state()
        if state.last_report_date == now.date():
            return
        report = write_daily_report(
            report_path=Path(self.config.service.report_path),
            journal_path=Path(self.config.service.journal_path),
            report_date=now.date(),
        )
        if report is not None:
            logger.info("Daily report written: %s", report)
            state = ServiceState(
                last_universe_date=state.last_universe_date,
                last_universe_time=state.last_universe_time,
                last_signal_time=state.last_signal_time,
                last_report_date=now.date(),
                symbols=state.symbols,
                intraday_symbols=state.intraday_symbols,
                last_warmup_date=state.last_warmup_date,
                last_cleanup_date=state.last_cleanup_date,
            )
            self.state_store.save_state(state)

    def _should_log_market_closed(self, next_open: datetime, now: datetime) -> bool:
        if self._last_next_open != next_open:
            self._last_next_open = next_open
            self._last_closed_log_at = now
            return True
        if self._last_closed_log_at is None:
            self._last_closed_log_at = now
            return True
        elapsed = (now - self._last_closed_log_at).total_seconds()
        if elapsed >= self.config.service.market_closed_log_minutes * 60:
            self._last_closed_log_at = now
            return True
        return False

    def _run_signal_cycle(
        self,
        symbols: list[str],
        now: datetime,
        execute: bool,
        run_type: str,
        intraday_symbols: set[str],
    ) -> tuple[set[str], int]:
        self._log_account_snapshot()
        end = now
        start = end - timedelta(days=self.config.data.lookback_days)
        bars = self.provider.get_bars(symbols, start=start, end=end, timeframe=self.config.data.timeframe, adjusted=True)
        latest_prices = (
            bars.groupby(level=0)["close"]
            .last()
            .astype(float)
            .to_dict()
        )
        fundamentals = self.provider.get_fundamentals(symbols)
        news_map = self._build_news_map(symbols, now)
        portfolio = self._load_portfolio()
        option_chain_provider = self.provider.get_option_chain if self.config.execution.allow_options else None
        decision = self.orchestrator.generate_orders(
            bars=bars,
            news_map=news_map,
            fundamentals_map=fundamentals,
            portfolio=portfolio,
            as_of=end,
            option_chain_provider=option_chain_provider,
        )
        logger.info("Decision: %s orders", len(decision.orders))
        self._log_top_signals(decision.top_signals)
        self.journal.log_signals(now, decision.top_signals)
        order_counts: dict[str, int] = {}
        for order in decision.orders:
            tag = order.strategy_tag or "untracked"
            order_counts[tag] = order_counts.get(tag, 0) + 1
        self.journal.log_orders(
            now,
            list(decision.orders),
            context={
                "equity": portfolio.total_value(latest_prices),
                "symbol_count": len(symbols),
                "min_signal_score": self.config.strategy.min_signal_score,
                "order_counts": order_counts,
                "allow_short": self.config.execution.allow_short,
                "allow_options": self.config.execution.allow_options,
                "run_type": run_type,
            },
        )

        if not execute:
            return intraday_symbols, len(decision.orders)

        for order in decision.orders:
            last_price = None
            try:
                if order.asset_class == "option" and order.limit_price is not None:
                    last_price = float(order.limit_price)
                else:
                    quotes = self.provider.get_latest_quotes([order.symbol])
                    quote = quotes.get(order.symbol)
                    if quote:
                        last_price = (quote.bid_price + quote.ask_price) / 2.0
            except Exception:
                logger.exception("Failed to fetch quote for %s", order.symbol)
            decision_result = self.risk_manager.approve_order(
                portfolio=portfolio,
                order=order,
                last_price=last_price or 0.0,
                daily_drawdown_pct=0.0,
                consecutive_losses=0,
            )
            if not decision_result.allowed:
                logger.info("Order rejected: %s", decision_result.reason)
                self.journal.log_rejection(now, order, decision_result.reason)
                continue
            order_id = self.broker.submit_order(order)
            logger.info("Submitted order %s for %s", order_id, order.symbol)
            self.journal.log_execution(now, order_id, order)
            if order.strategy_tag and order.strategy_tag.startswith("tactical"):
                intraday_symbols.add(order.symbol)
        return intraday_symbols, len(decision.orders)

    def run_once(self) -> None:
        clock = self.broker.client.get_clock()
        now = now_utc()
        if not clock.is_open:
            self._maybe_run_warmup(clock, now)
            self._maybe_post_close_cleanup(now)
            self._maybe_write_report(now)
            if self._should_log_market_closed(clock.next_open, now):
                logger.info("Market closed. Next open: %s", clock.next_open)
            return

        state = self.state_store.load_state()
        symbols = state.symbols
        if self._should_refresh_universe(state, now):
            symbols = self._refresh_universe(now)

        if not symbols:
            logger.warning("No symbols available; skipping cycle.")
            return

        if not self._should_run_signals(state, now):
            return

        if self._should_close_intraday(clock, now):  # type: ignore[arg-type]
            self._close_intraday_positions()
        intraday_symbols, _ = self._run_signal_cycle(
            symbols=symbols,
            now=now,
            execute=self.execute,
            run_type="session",
            intraday_symbols=set(state.intraday_symbols),
        )
        updated = ServiceState(
            last_universe_date=state.last_universe_date,
            last_universe_time=state.last_universe_time,
            last_signal_time=now,
            last_report_date=state.last_report_date,
            symbols=state.symbols,
            intraday_symbols=sorted(intraday_symbols),
            last_warmup_date=state.last_warmup_date,
            last_cleanup_date=state.last_cleanup_date,
        )
        self.state_store.save_state(updated)
        if self.execute:
            return

    def run_forever(self) -> None:
        logger.info("Service started. Execute=%s", self.execute)
        while True:
            try:
                self.run_once()
            except Exception:
                logger.exception("Service cycle failed")
            time.sleep(self.config.service.loop_interval_seconds)
