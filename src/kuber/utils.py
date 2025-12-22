"""Shared utility functions."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Iterator, TypeVar

T = TypeVar("T")


def chunked(items: Iterable[T], size: int) -> Iterator[list[T]]:
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
