"""Strategy decision models."""

from __future__ import annotations

from dataclasses import dataclass, field

from kuber.execution.orders import OrderRequest
from kuber.signals.models import SignalBundle


@dataclass(frozen=True)
class StrategyDecision:
    orders: tuple[OrderRequest, ...]
    notes: str
    top_signals: tuple[SignalBundle, ...] = ()
    signal_map: dict[str, float] = field(default_factory=dict)
