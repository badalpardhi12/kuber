"""Broker interface definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kuber.execution.orders import OrderRequest, OrderFill


class Broker(ABC):
    @abstractmethod
    def submit_order(self, order: OrderRequest) -> str:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_account(self) -> dict:
        raise NotImplementedError

    @abstractmethod
    def list_open_orders(self) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def list_positions(self) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def get_recent_fills(self, limit: int = 50) -> list[OrderFill]:
        raise NotImplementedError
