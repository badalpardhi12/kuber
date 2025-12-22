"""Position sizing helpers."""

from __future__ import annotations


def size_by_risk(
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
    max_position_pct: float,
) -> float:
    risk_per_unit = abs(entry_price - stop_price)
    if risk_per_unit <= 0:
        return 0.0
    raw_qty = (equity * risk_pct) / risk_per_unit
    max_qty = (equity * max_position_pct) / entry_price
    return max(0.0, min(raw_qty, max_qty))
