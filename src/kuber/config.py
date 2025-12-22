"""Configuration models and loaders for Kuber."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
import os

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SECRETS_FILE = Path("secrets.env")


class AlpacaConfig(BaseModel):
    api_key: Optional[SecretStr] = Field(default=None, repr=False)
    secret_key: Optional[SecretStr] = Field(default=None, repr=False)
    paper: bool = True
    trading_url: Optional[str] = None
    data_url: Optional[str] = None
    news_url: Optional[str] = None
    options_feed: Optional[str] = None
    data_feed: Optional[str] = None


class DataConfig(BaseModel):
    primary_provider: str = "alpaca"
    fallback_providers: list[str] = Field(default_factory=lambda: ["yfinance"])
    timeframe: str = "1Day"
    lookback_days: int = 120
    news_lookback_days: int = 7
    news_max_symbols: int = 50
    use_adjusted: bool = True


class UniverseConfig(BaseModel):
    min_price: float = 5.0
    min_dollar_volume: float = 5_000_000.0
    max_symbols: int = 200
    volatility_lookback_days: int = 60
    momentum_lookback_days: int = 120
    fundamental_weight: float = 0.35
    momentum_weight: float = 0.35
    liquidity_weight: float = 0.20
    volatility_weight: float = 0.10


class StrategyConfig(BaseModel):
    long_term_allocation: float = 0.60
    short_term_allocation: float = 0.25
    cash_reserve: float = 0.15
    long_term_rebalance_days: int = 21
    short_term_signal_interval_minutes: int = 30
    max_core_positions: int = 12
    max_short_positions: int = 10
    min_signal_score: float = 0.6
    options_enabled: bool = True
    option_min_dte: int = 7
    option_max_dte: int = 45
    option_moneyness: float = 0.03
    option_max_spread_pct: float = 0.20
    option_trade_risk_pct: float = 0.01
    option_use_for_bullish: bool = True
    option_use_for_bearish: bool = True
    top_signal_count: int = 5

    @model_validator(mode="after")
    def validate_allocations(self) -> "StrategyConfig":
        total = self.long_term_allocation + self.short_term_allocation + self.cash_reserve
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Allocations must sum to 1.0")
        return self


class RiskConfig(BaseModel):
    max_trade_risk_pct: float = 0.015
    max_position_pct: float = 0.12
    max_portfolio_leverage: float = 1.5
    daily_loss_limit_pct: float = 0.03
    max_consecutive_losses: int = 5
    min_stop_atr_multiple: float = 1.5


class ExecutionConfig(BaseModel):
    allow_short: bool = True
    allow_options: bool = True
    use_brackets: bool = True
    slippage_bps: float = 2.0
    commission_bps: float = 0.0


class BacktestConfig(BaseModel):
    start: str = "2018-01-01"
    end: str = "2024-12-31"
    initial_equity: float = 100_000.0
    rebalance_frequency_days: int = 5
    use_fallback_data: bool = True


class ServiceConfig(BaseModel):
    loop_interval_seconds: int = 60
    signal_interval_minutes: int = 15
    universe_refresh_minutes: int = 60 * 6
    state_path: str = ".kuber/state.sqlite"
    close_positions_before_close_minutes: int = 15
    auto_close_intraday: bool = True
    warmup_before_open_minutes: int = 30
    post_close_cleanup_minutes: int = 30
    market_closed_log_minutes: int = 30
    journal_path: str = ".kuber/journal"
    report_path: str = ".kuber/reports"


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KUBER_", env_nested_delimiter="__")

    alpaca: AlpacaConfig = Field(default_factory=AlpacaConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    service: ServiceConfig = Field(default_factory=ServiceConfig)


@dataclass(frozen=True)
class SecretsLoadResult:
    path: Path
    loaded_keys: tuple[str, ...]


def _parse_env_lines(lines: Iterable[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip().strip('"').strip("'")
    return parsed


def load_secrets_file(path: Path) -> Optional[SecretsLoadResult]:
    if not path.exists():
        return None
    data = _parse_env_lines(path.read_text().splitlines())
    for key, value in data.items():
        os.environ.setdefault(key, value)
    return SecretsLoadResult(path=path, loaded_keys=tuple(sorted(data.keys())))


def load_config(secrets_file: Optional[Path] = None) -> AppConfig:
    if secrets_file is None:
        secrets_file = DEFAULT_SECRETS_FILE
    load_secrets_file(secrets_file)
    return AppConfig()
