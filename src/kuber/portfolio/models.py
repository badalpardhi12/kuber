"""Portfolio state models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float
    asset_class: str = "equity"
    entry_time: datetime | None = None
    stop_loss: float | None = None
    take_profit: float | None = None

    def market_value(self, last_price: float) -> float:
        return self.qty * last_price


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    def total_value(self, prices: dict[str, float]) -> float:
        value = self.cash
        for symbol, position in self.positions.items():
            price = prices.get(symbol, position.avg_price)
            value += position.market_value(price)
        return value

    def exposure(self) -> float:
        return sum(abs(pos.qty * pos.avg_price) for pos in self.positions.values())

    def apply_fill(self, symbol: str, qty: float, price: float, asset_class: str = "equity") -> None:
        self.cash -= qty * price
        if symbol in self.positions:
            existing = self.positions[symbol]
            new_qty = existing.qty + qty
            if new_qty == 0:
                del self.positions[symbol]
                return
            existing.avg_price = (existing.avg_price * existing.qty + price * qty) / new_qty
            existing.qty = new_qty
        else:
            self.positions[symbol] = Position(
                symbol=symbol,
                qty=qty,
                avg_price=price,
                asset_class=asset_class,
                entry_time=datetime.utcnow(),
            )
