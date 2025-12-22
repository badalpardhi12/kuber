"""CLI entry points for Kuber."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import typer
from rich import print

from kuber.backtest.engine import BacktestEngine
from kuber.config import load_config
from kuber.data.factory import build_provider
from kuber.execution.alpaca import AlpacaBroker
from kuber.logging import setup_logging
from kuber.portfolio.models import Portfolio
from kuber.service.runner import ServiceRunner
from kuber.strategy.orchestrator import StrategyOrchestrator
from kuber.universe.selector import UniverseSelector
from kuber.utils import now_utc

app = typer.Typer(help="Kuber trading platform CLI")
logger = logging.getLogger(__name__)


@app.command()
def select_universe() -> None:
    """Select an intelligent universe of symbols."""
    setup_logging()
    config = load_config()
    provider = build_provider(config, use_fallback=False)
    selector = UniverseSelector(provider, config.universe)
    logger.info("Selecting universe.")
    selection = selector.select(as_of=now_utc())
    print(f"Selected {len(selection.symbols)} symbols")
    print(selection.symbols[:20])


@app.command()
def backtest(symbols: str = "") -> None:
    """Run a backtest on the selected universe or provided symbols."""
    setup_logging()
    config = load_config()
    provider = build_provider(config, use_fallback=config.backtest.use_fallback_data)
    if symbols:
        symbol_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        selector = UniverseSelector(provider, config.universe)
        selection = selector.select(as_of=now_utc())
        symbol_list = selection.symbols[: min(50, len(selection.symbols))]
    logger.info("Running backtest with %s symbols.", len(symbol_list))
    orchestrator = StrategyOrchestrator(
        config.strategy,
        config.risk,
        allow_short=config.execution.allow_short,
        allow_options=config.execution.allow_options,
    )
    engine = BacktestEngine(provider, orchestrator, config.backtest, config.risk, config.execution)
    result = engine.run(symbol_list)
    print("Backtest metrics:")
    for key, value in result.metrics.items():
        print(f"- {key}: {value:.4f}")
    if not result.orders:
        logger.warning(
            "No orders were generated. Consider lowering KUBER_STRATEGY__MIN_SIGNAL_SCORE or widening lookback."
        )


@app.command()
def paper_run(execute: bool = False) -> None:
    """Run one decision cycle and optionally submit to Alpaca paper trading."""
    setup_logging()
    config = load_config()
    provider = build_provider(config, use_fallback=False)
    selector = UniverseSelector(provider, config.universe)
    selection = selector.select(as_of=now_utc())
    symbols = selection.symbols[: min(25, len(selection.symbols))]

    end = now_utc()
    start = end - timedelta(days=config.data.lookback_days)
    bars = provider.get_bars(symbols, start=start, end=end, timeframe=config.data.timeframe, adjusted=True)
    fundamentals = provider.get_fundamentals(symbols)
    orchestrator = StrategyOrchestrator(
        config.strategy,
        config.risk,
        allow_short=config.execution.allow_short,
        allow_options=config.execution.allow_options,
    )
    portfolio = Portfolio(cash=config.backtest.initial_equity)
    option_chain_provider = provider.get_option_chain if config.execution.allow_options else None
    decision = orchestrator.generate_orders(
        bars=bars,
        news_map={},
        fundamentals_map=fundamentals,
        portfolio=portfolio,
        as_of=end,
        option_chain_provider=option_chain_provider,
    )
    if not decision.orders:
        print("No orders generated.")
    else:
        print(f"Generated {len(decision.orders)} orders.")
        for order in decision.orders:
            stop_loss = float(order.stop_loss) if order.stop_loss is not None else None
            take_profit = float(order.take_profit) if order.take_profit is not None else None
            print(
                "OrderRequest("
                f"symbol='{order.symbol}', qty={float(order.qty):.4f}, side='{order.side}', "
                f"order_type='{order.order_type}', time_in_force='{order.time_in_force}', "
                f"limit_price={order.limit_price}, stop_loss={stop_loss}, take_profit={take_profit}, "
                f"asset_class='{order.asset_class}', legs={order.legs}, "
                f"strategy_tag='{order.strategy_tag}', signal_score={order.signal_score}, "
                f"underlying_symbol='{order.underlying_symbol}')"
            )

    if execute and decision.orders:
        broker = AlpacaBroker(config.alpaca)
        for order in decision.orders:
            order_id = broker.submit_order(order)
            print(f"Submitted {order.symbol} {order.side} {order.qty} -> {order_id}")


@app.command()
def service(execute: bool = False) -> None:
    """Run the continuous trading service loop."""
    setup_logging()
    config = load_config()
    runner = ServiceRunner(config, execute=execute)
    runner.run_forever()


if __name__ == "__main__":
    app()
