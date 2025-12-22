"""Signal data structures."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class SignalScore:
    name: str
    value: float
    confidence: float


@dataclass(frozen=True)
class SignalBundle:
    symbol: str
    timestamp: datetime
    scores: tuple[SignalScore, ...]
    composite: float
