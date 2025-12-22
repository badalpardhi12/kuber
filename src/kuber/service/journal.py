"""Structured journaling for strategy decisions and executions."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from kuber.execution.orders import OrderRequest
from kuber.signals.models import SignalBundle


class Journal:
    def __init__(self, base_path: Path) -> None:
        self.base_path = base_path
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _path_for(self, timestamp: datetime) -> Path:
        return self.base_path / f"{timestamp.date().isoformat()}.jsonl"

    def _serialize_signal(self, signal: SignalBundle) -> dict[str, Any]:
        return {
            "symbol": signal.symbol,
            "timestamp": signal.timestamp.isoformat(),
            "composite": signal.composite,
            "scores": [
                {"name": score.name, "value": score.value, "confidence": score.confidence}
                for score in signal.scores
            ],
        }

    def _serialize_order(self, order: OrderRequest) -> dict[str, Any]:
        return {
            "symbol": order.symbol,
            "qty": order.qty,
            "side": order.side,
            "order_type": order.order_type,
            "time_in_force": order.time_in_force,
            "limit_price": order.limit_price,
            "stop_loss": order.stop_loss,
            "take_profit": order.take_profit,
            "asset_class": order.asset_class,
            "strategy_tag": order.strategy_tag,
            "signal_score": order.signal_score,
            "underlying_symbol": order.underlying_symbol,
        }

    def write(self, timestamp: datetime, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": timestamp.isoformat(),
            "event": event_type,
            "payload": payload,
        }
        path = self._path_for(timestamp)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def log_universe(self, timestamp: datetime, symbols: list[str]) -> None:
        self.write(timestamp, "universe_refresh", {"symbol_count": len(symbols)})

    def log_signals(self, timestamp: datetime, top_signals: tuple[SignalBundle, ...]) -> None:
        payload = {
            "top_signals": [self._serialize_signal(signal) for signal in top_signals]
        }
        self.write(timestamp, "signals", payload)

    def log_orders(
        self,
        timestamp: datetime,
        orders: list[OrderRequest],
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        payload: dict[str, Any] = {"orders": [self._serialize_order(order) for order in orders]}
        if context:
            payload["context"] = context
        self.write(timestamp, "orders", payload)

    def log_execution(self, timestamp: datetime, order_id: str, order: OrderRequest) -> None:
        payload = {"order_id": order_id, "order": self._serialize_order(order)}
        self.write(timestamp, "execution", payload)

    def log_rejection(self, timestamp: datetime, order: OrderRequest, reason: str) -> None:
        payload = {"order": self._serialize_order(order), "reason": reason}
        self.write(timestamp, "rejection", payload)

    def log_account_snapshot(self, timestamp: datetime, account: dict, positions: list[dict]) -> None:
        payload = {
            "account": account,
            "positions": positions,
        }
        self.write(timestamp, "account_snapshot", payload)

    def log_close(self, timestamp: datetime, symbols: list[str]) -> None:
        self.write(timestamp, "close_intraday", {"symbols": symbols})
