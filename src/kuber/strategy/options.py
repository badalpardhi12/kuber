"""Option selection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from kuber.data.models import OptionChain, OptionContract


@dataclass(frozen=True)
class OptionSelection:
    contract: OptionContract
    mid_price: float
    spread_pct: float


class OptionSelector:
    def __init__(
        self,
        min_dte: int,
        max_dte: int,
        max_spread_pct: float,
        moneyness: float,
    ) -> None:
        self.min_dte = min_dte
        self.max_dte = max_dte
        self.max_spread_pct = max_spread_pct
        self.moneyness = moneyness

    def select(self, chain: OptionChain, underlying_price: float, direction: str) -> Optional[OptionSelection]:
        today = date.today()
        target_type = "call" if direction == "bull" else "put"
        candidates: list[OptionSelection] = []
        for contract in chain.contracts:
            if contract.contract_type.lower() != target_type:
                continue
            dte = (contract.expiration - today).days
            if dte < self.min_dte or dte > self.max_dte:
                continue
            if contract.bid is None or contract.ask is None:
                continue
            if contract.bid <= 0 or contract.ask <= 0:
                continue
            mid = (contract.bid + contract.ask) / 2.0
            if mid <= 0:
                continue
            spread_pct = (contract.ask - contract.bid) / mid
            if spread_pct > self.max_spread_pct:
                continue
            strike_diff = abs(contract.strike_price / underlying_price - 1.0)
            if strike_diff > self.moneyness:
                continue
            candidates.append(OptionSelection(contract=contract, mid_price=mid, spread_pct=spread_pct))

        if not candidates:
            return None

        candidates.sort(
            key=lambda c: (
                abs(c.contract.strike_price / underlying_price - 1.0),
                c.contract.expiration,
                c.spread_pct,
            )
        )
        return candidates[0]
