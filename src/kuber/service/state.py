"""Persistent state storage for the service runner."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ServiceState:
    last_universe_date: Optional[date]
    last_universe_time: Optional[datetime]
    last_signal_time: Optional[datetime]
    last_report_date: Optional[date]
    symbols: list[str]
    intraday_symbols: list[str]
    last_warmup_date: Optional[date]
    last_cleanup_date: Optional[date]


class StateStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)"
            )

    def get(self, key: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def load_state(self) -> ServiceState:
        last_universe_raw = self.get("last_universe_date")
        last_universe_time_raw = self.get("last_universe_time")
        last_signal_raw = self.get("last_signal_time")
        last_report_raw = self.get("last_report_date")
        last_warmup_raw = self.get("last_warmup_date")
        last_cleanup_raw = self.get("last_cleanup_date")
        symbols_raw = self.get("symbols")
        intraday_raw = self.get("intraday_symbols")
        last_universe_date = (
            date.fromisoformat(last_universe_raw) if last_universe_raw else None
        )
        last_universe_time = (
            datetime.fromisoformat(last_universe_time_raw) if last_universe_time_raw else None
        )
        last_signal_time = datetime.fromisoformat(last_signal_raw) if last_signal_raw else None
        last_report_date = date.fromisoformat(last_report_raw) if last_report_raw else None
        last_warmup_date = date.fromisoformat(last_warmup_raw) if last_warmup_raw else None
        last_cleanup_date = date.fromisoformat(last_cleanup_raw) if last_cleanup_raw else None
        symbols = json.loads(symbols_raw) if symbols_raw else []
        intraday_symbols = json.loads(intraday_raw) if intraday_raw else []
        return ServiceState(
            last_universe_date=last_universe_date,
            last_universe_time=last_universe_time,
            last_signal_time=last_signal_time,
            last_report_date=last_report_date,
            symbols=symbols,
            intraday_symbols=intraday_symbols,
            last_warmup_date=last_warmup_date,
            last_cleanup_date=last_cleanup_date,
        )

    def save_state(self, state: ServiceState) -> None:
        if state.last_universe_date:
            self.set("last_universe_date", state.last_universe_date.isoformat())
        if state.last_universe_time:
            self.set("last_universe_time", state.last_universe_time.isoformat())
        if state.last_signal_time:
            self.set("last_signal_time", state.last_signal_time.isoformat())
        if state.last_report_date:
            self.set("last_report_date", state.last_report_date.isoformat())
        if state.last_warmup_date:
            self.set("last_warmup_date", state.last_warmup_date.isoformat())
        if state.last_cleanup_date:
            self.set("last_cleanup_date", state.last_cleanup_date.isoformat())
        self.set("symbols", json.dumps(state.symbols))
        self.set("intraday_symbols", json.dumps(state.intraday_symbols))
