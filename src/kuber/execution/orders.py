"""Order models used by strategies and brokers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

OrderSide = Literal["buy", "sell"]
OrderType = Literal["market", "limit"]
AssetClass = Literal["equity", "option"]


@dataclass(frozen=True)
class OptionLeg:
    symbol: str
    side: OrderSide
    ratio_qty: int


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    qty: float
    side: OrderSide
    order_type: OrderType = "market"
    time_in_force: str = "day"
    limit_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    asset_class: AssetClass = "equity"
    legs: tuple[OptionLeg, ...] = ()
    strategy_tag: Optional[str] = None
    signal_score: Optional[float] = None
    underlying_symbol: Optional[str] = None


@dataclass(frozen=True)
class OrderFill:
    order_id: str
    symbol: str
    qty: float
    fill_price: float
    side: OrderSide
