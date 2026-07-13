"""Boundary module: the only place data is loaded from sf_quant.

BARRA stores returns, specific returns, specific risk, and factor returns
in percent; every loader here converts to decimals so the rest of the
codebase never sees percent.
"""

import datetime as dt

import polars as pl
import sf_quant.data as sfd

from .config import DATA_ROOT, DATABASE, DataConfig

sfd.env(root=DATA_ROOT, database=DATABASE)

ASSET_COLUMNS = [
    "date",
    "barrid",
    "return",
    "specific_risk",
    "predicted_beta",
    "market_cap",
    "historical_beta",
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
    return (
        sfd.load_assets(
            start=config.start,
            end=config.end,
            in_universe=True,
            columns=ASSET_COLUMNS,
        )
        .with_columns(_pct_to_decimal("return", "specific_risk"))
        .sort("barrid", "date")
    )


def load_return_history(start: dt.date, end: dt.date) -> pl.DataFrame:
    """(date, barrid, return, specific_return), padded back PAD_DAYS before
    `start` so per-asset rolling windows are full at `start`."""
    return (
        sfd.load_assets(
            start=_padded(start),
            end=end,
            in_universe=True,
            columns=["date", "barrid", "return", "specific_return"],
        )
        .with_columns(_pct_to_decimal("return", "specific_return"))
        .sort("barrid", "date")
    )


def load_factor_return_history(start: dt.date, end: dt.date) -> pl.DataFrame:
    """Wide (date, <factor>...) daily BARRA factor returns, padded like
    load_return_history."""
    df = sfd.load_factors(start=_padded(start), end=end).sort("date")
    factor_cols = [c for c in df.columns if c != "date"]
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
