"""Alpaca broker adapter."""

from __future__ import annotations

from typing import Iterable

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderType, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    OptionLegRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from kuber.config import AlpacaConfig
from kuber.execution.broker import Broker
from kuber.execution.orders import OrderFill, OrderRequest


class AlpacaBroker(Broker):
    def __init__(self, config: AlpacaConfig) -> None:
        api_key = config.api_key.get_secret_value() if config.api_key else None
        secret_key = config.secret_key.get_secret_value() if config.secret_key else None
        self.client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=config.paper,
            url_override=config.trading_url,
        )

    def _build_order(self, order: OrderRequest):
        side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL
        order_class = OrderClass.SIMPLE
        legs = None
        if order.legs:
            order_class = OrderClass.MLEG
            legs = [
                OptionLegRequest(
                    symbol=leg.symbol,
                    ratio_qty=leg.ratio_qty,
                    side=OrderSide.BUY if leg.side == "buy" else OrderSide.SELL,
                )
                for leg in order.legs
            ]
        take_profit = TakeProfitRequest(limit_price=order.take_profit) if order.take_profit else None
        stop_loss = StopLossRequest(stop_price=order.stop_loss) if order.stop_loss else None
        if take_profit or stop_loss:
            order_class = OrderClass.BRACKET
        if order.order_type == "limit":
            return LimitOrderRequest(
                symbol=order.symbol,
                qty=order.qty,
                side=side,
                type=OrderType.LIMIT,
                time_in_force=TimeInForce(order.time_in_force),
                limit_price=order.limit_price,
                order_class=order_class,
                legs=legs,
                take_profit=take_profit,
                stop_loss=stop_loss,
            )
        return MarketOrderRequest(
            symbol=order.symbol,
            qty=order.qty,
            side=side,
            type=OrderType.MARKET,
            time_in_force=TimeInForce(order.time_in_force),
            order_class=order_class,
            legs=legs,
            take_profit=take_profit,
            stop_loss=stop_loss,
        )

    def submit_order(self, order: OrderRequest) -> str:
        request = self._build_order(order)
        response = self.client.submit_order(request)
        return str(response.id)

    def cancel_order(self, order_id: str) -> None:
        self.client.cancel_order_by_id(order_id)

    def get_account(self) -> dict:
        account = self.client.get_account()
        return account.model_dump()

    def list_open_orders(self) -> list[dict]:
        orders = self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
        return [order.model_dump() for order in orders]

    def list_positions(self) -> list[dict]:
        positions = self.client.get_all_positions()
        return [position.model_dump() for position in positions]

    def get_recent_fills(self, limit: int = 50) -> list[OrderFill]:
        orders = self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=limit))
        fills: list[OrderFill] = []
        for order in orders:
            if order.filled_qty and order.filled_avg_price:
                side = "buy" if order.side == OrderSide.BUY else "sell"
                fills.append(
                    OrderFill(
                        order_id=str(order.id),
                        symbol=order.symbol,
                        qty=float(order.filled_qty),
                        fill_price=float(order.filled_avg_price),
                        side=side,
                    )
                )
        return fills
