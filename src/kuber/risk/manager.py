"""Risk management checks for orders and portfolio exposure."""

from __future__ import annotations

from dataclasses import dataclass

from kuber.config import RiskConfig
from kuber.execution.orders import OrderRequest
from kuber.portfolio.models import Portfolio


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def approve_order(
        self,
        portfolio: Portfolio,
        order: OrderRequest,
        last_price: float,
        daily_drawdown_pct: float,
        consecutive_losses: int,
    ) -> RiskDecision:
        if daily_drawdown_pct >= self.config.daily_loss_limit_pct:
            return RiskDecision(False, "Daily loss limit reached")
        if consecutive_losses >= self.config.max_consecutive_losses:
            return RiskDecision(False, "Consecutive loss limit reached")

        equity = portfolio.cash + portfolio.exposure()
        projected_exposure = portfolio.exposure() + abs(order.qty * last_price)
        leverage = projected_exposure / max(equity, 1.0)
        if leverage > self.config.max_portfolio_leverage:
            return RiskDecision(False, "Leverage limit exceeded")

        position_value = abs(order.qty * last_price)
        if position_value > equity * self.config.max_position_pct:
            return RiskDecision(False, "Position size too large")

        return RiskDecision(True, "Approved")
