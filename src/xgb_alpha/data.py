"""Boundary module: the only place data is loaded from sf_quant.

BARRA stores returns, specific returns, specific risk, and factor returns
in percent; every loader here converts to decimals so the rest of the
codebase never sees percent.
"""

import datetime as dt
import os
from functools import lru_cache

import polars as pl
import sf_quant.data as sfd

from .config import DATA_ROOT, DATABASE, DataConfig
from .log import log

# Real env vars, not just sfd.env(): child processes (Ray workers in
# backtest_parallel) import sf_quant fresh and read ROOT/DATABASE themselves.
os.environ.setdefault("ROOT", DATA_ROOT)
os.environ.setdefault("DATABASE", DATABASE)
sfd.env(root=DATA_ROOT, database=DATABASE)

ASSET_COLUMNS = [
    "date",
    "barrid",
    "return",
    "specific_risk",
    "predicted_beta",
    "market_cap",
    "historical_beta",
    "total_risk",
    "yield",
]

# Padded (date, barrid, ...) columns behind the liquidity signals.
LIQUIDITY_COLUMNS = [
    "date",
    "barrid",
    "return",
    "price",
    "daily_volume",
    "average_daily_volume_60",
    "market_cap",
]

# Calendar-day padding that guarantees >= 252 trading days of history, so
# rolling signal windows are already full on the first universe date.
PAD_DAYS = 400


def _pct_to_decimal(*columns: str) -> list[pl.Expr]:
    return [pl.col(c).truediv(100) for c in columns]


def _padded(start: dt.date) -> dt.date:
    return start - dt.timedelta(days=PAD_DAYS)


def load_universe(config: DataConfig) -> pl.DataFrame:
    """Long frame keyed (date, barrid) with returns and BARRA risk fields."""
    log(f"load_universe: {config.start}..{config.end}")
    df = (
        sfd.load_assets(
            start=config.start,
            end=config.end,
            in_universe=True,
            columns=ASSET_COLUMNS,
        )
        .with_columns(_pct_to_decimal("return", "specific_risk", "total_risk"))
        .sort("barrid", "date")
    )
    log(f"load_universe: {df.height} rows")
    return df


@lru_cache(maxsize=1)
def load_return_history(start: dt.date, end: dt.date) -> pl.DataFrame:
    """(date, barrid, return, specific_return), padded back PAD_DAYS before
    `start` so per-asset rolling windows are full at `start`.

    Cached: six signals share this frame within one prepare run.
    """
    log(f"load_return_history: {_padded(start)}..{end}")
    df = (
        sfd.load_assets(
            start=_padded(start),
            end=end,
            in_universe=True,
            columns=["date", "barrid", "return", "specific_return"],
        )
        .with_columns(_pct_to_decimal("return", "specific_return"))
        .sort("barrid", "date")
    )
    log(f"load_return_history: {df.height} rows")
    return df


@lru_cache(maxsize=1)
def load_liquidity_history(start: dt.date, end: dt.date) -> pl.DataFrame:
    """(date, barrid, return, price, daily_volume, average_daily_volume_60,
    market_cap), padded like load_return_history so the trailing Amihud window
    is full on the first universe date.

    Cached: the turnover and illiquidity signals share this frame. Returns are
    decimals; prices and volumes are raw (both signals log-transform them, and
    the cross-sectional z-score absorbs any remaining scale).
    """
    log(f"load_liquidity_history: {_padded(start)}..{end}")
    df = (
        sfd.load_assets(
            start=_padded(start),
            end=end,
            in_universe=True,
            columns=LIQUIDITY_COLUMNS,
        )
        .with_columns(_pct_to_decimal("return"))
        .sort("barrid", "date")
    )
    log(f"load_liquidity_history: {df.height} rows")
    return df


@lru_cache(maxsize=1)
def load_factor_return_history(start: dt.date, end: dt.date) -> pl.DataFrame:
    """Wide (date, <factor>...) daily BARRA factor returns, padded like
    load_return_history. Cached: three signals share this frame."""
    df = sfd.load_factors(start=_padded(start), end=end).sort("date")
    factor_cols = [c for c in df.columns if c != "date"]
    log(f"load_factor_return_history: {df.height} days x {len(factor_cols)} factors")
    return df.with_columns(_pct_to_decimal(*factor_cols))


def load_exposures(start: dt.date, end: dt.date, factors: list[str]) -> pl.DataFrame:
    """(date, barrid, <factor>...) BARRA exposures for in-universe assets,
    nulls filled with 0 (no exposure)."""
    return sfd.load_exposures(
        start=start,
        end=end,
        in_universe=True,
        columns=["date", "barrid", *factors],
    ).with_columns(pl.col(f).fill_null(0.0) for f in factors)
