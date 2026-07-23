"""Shared signal math and BARRA factor groupings, internal to this package.

Signal modules stay one-file-per-signal; anything two of them share lives
here. All data access goes through xgb_alpha.data loaders, which pad
history so rolling windows are full on the first universe date and return
decimals (never percent).
"""

import datetime as dt

import polars as pl

from ..data import (
    load_exposures,
    load_factor_return_history,
    load_liquidity_history,
    load_return_history,
)
from ..log import log

# BARRA USSLOW factor groups (USE4 nominal names). COUNTRY is excluded.
STYLE_FACTORS = [
    f"USSLOWL_{f}"
    for f in [
        "BETA", "DIVYILD", "EARNQLTY", "EARNYILD", "GROWTH", "LEVERAGE",
        "LIQUIDTY", "LTREVRSL", "MGMTQLTY", "MIDCAP", "MOMENTUM", "PROFIT",
        "PROSPECT", "RESVOL", "SIZE", "VALUE",
    ]
]

INDUSTRY_FACTORS = [
    f"USSLOWL_{f}"
    for f in [
        "AERODEF", "AIRLINES", "ALUMSTEL", "APPAREL", "AUTO", "BANKS",
        "BEVTOB", "BIOLIFE", "BLDGPROD", "CHEM", "CNSTENG", "CNSTMACH",
        "CNSTMATL", "COMMEQP", "COMPELEC", "COMSVCS", "CONGLOM", "CONTAINR",
        "DISTRIB", "DIVFIN", "ELECEQP", "ELECUTIL", "FOODPROD", "FOODRET",
        "GASUTIL", "HLTHEQP", "HLTHSVCS", "HOMEBLDG", "HOUSEDUR", "INDMACH",
        "INSURNCE", "INTERNET", "LEISPROD", "LEISSVCS", "LIFEINS", "MEDIA",
        "MGDHLTH", "MULTUTIL", "OILGSCON", "OILGSDRL", "OILGSEQP", "OILGSEXP",
        "PAPER", "PHARMA", "PRECMTLS", "PSNLPROD", "REALEST", "RESTAUR",
        "ROADRAIL", "SEMICOND", "SEMIEQP", "SOFTWARE", "SPLTYRET", "SPTYCHEM",
        "SPTYSTOR", "TELECOM", "TRADECO", "TRANSPRT", "WIRELESS",
    ]
]

# Trading-day window conventions shared across the momentum family.
ONE_WEEK = 5
ONE_MONTH = 21
THREE_MONTHS = 63
TWELVE_MONTHS = 252


def date_range(universe: pl.DataFrame) -> tuple[dt.date, dt.date]:
    return universe.get_column("date").min(), universe.get_column("date").max()


def trailing_return(column: str, window: int, skip: int) -> pl.Expr:
    """Cumulative log return over the `window` days ending `skip` days ago."""
    return pl.col(column).log1p().rolling_sum(window).shift(skip)


def asset_momentum(
    universe: pl.DataFrame, column: str, window: int, skip: int, name: str
) -> pl.DataFrame:
    """Per-asset trailing-return momentum on `column` ("return" or
    "specific_return") from padded history."""
    start, end = date_range(universe)
    return load_return_history(start, end).select(
        "date",
        "barrid",
        trailing_return(column, window, skip).over("barrid").alias(name),
    )


def asset_volatility(
    universe: pl.DataFrame, column: str, window: int, name: str
) -> pl.DataFrame:
    """Per-asset rolling standard deviation of `column` from padded history."""
    start, end = date_range(universe)
    return load_return_history(start, end).select(
        "date",
        "barrid",
        pl.col(column).rolling_std(window).over("barrid").alias(name),
    )


def factor_momentum(
    universe: pl.DataFrame,
    factors: list[str],
    window: int,
    skip: int,
    name: str,
    cross_sectional: bool,
) -> pl.DataFrame:
    """Vol-scaled factor momentum mapped to assets via BARRA exposures.

    Per factor: rolling_sum(log return, window) / rolling_std(...), lagged
    `skip` days. With cross_sectional=True the scores are z-scored across
    `factors` per date (relative rotation within the group); otherwise they
    stay time-series (absolute trend per factor). Asset value is the
    exposure-weighted sum of factor scores.

    Exposures are loaded and joined one year at a time — the full wide
    exposure frame over 15 years does not fit in worker memory.
    """
    start, end = date_range(universe)
    returns = load_factor_return_history(start, end)

    log_ret = {f: pl.col(f).log1p() for f in factors}
    scores = returns.select(
        "date",
        *[
            (log_ret[f].rolling_sum(window) / log_ret[f].rolling_std(window))
            .shift(skip)
            .alias(f)
            for f in factors
        ],
    ).drop_nulls()

    if cross_sectional:
        mean = pl.mean_horizontal(factors)
        std = (
            pl.sum_horizontal([(pl.col(f) - mean) ** 2 for f in factors])
            .truediv(len(factors) - 1)
            .sqrt()
        )
        scores = scores.with_columns(
            ((pl.col(f) - mean) / std).alias(f) for f in factors
        )

    chunks = []
    for year in range(start.year, end.year + 1):
        year_start = max(start, dt.date(year, 1, 1))
        year_end = min(end, dt.date(year, 12, 31))
        exposures = load_exposures(year_start, year_end, factors)
        chunks.append(
            exposures.join(scores, on="date", how="inner", suffix="_score").select(
                "date",
                "barrid",
                pl.sum_horizontal(
                    [pl.col(f) * pl.col(f"{f}_score") for f in factors]
                ).alias(name),
            )
        )
        log(f"{name}: year {year} mapped ({chunks[-1].height} rows)")
    return pl.concat(chunks)


def style_exposure(universe: pl.DataFrame, factor: str, name: str) -> pl.DataFrame:
    """A single BARRA style exposure passed through as a signal."""
    start, end = date_range(universe)
    return load_exposures(start, end, [factor]).select(
        "date", "barrid", pl.col(factor).alias(name)
    )


def universe_column(universe: pl.DataFrame, column: str, name: str) -> pl.DataFrame:
    """A column already on the universe frame passed through as a signal."""
    return universe.select("date", "barrid", pl.col(column).alias(name))


def price_index(column: str = "return") -> pl.Expr:
    """Per-asset total-return index from daily returns.

    Used instead of the raw `price` column wherever a signal compares today's
    level to a trailing one: `price` is not split-adjusted, so an unadjusted
    2-for-1 would read as a 50% drawdown from the high. `return` is a total
    return, so an index cumulated from it is clean. The arbitrary base cancels
    in any ratio.
    """
    return pl.col(column).log1p().cum_sum().over("barrid").exp()


def dollar_volume(price: str, volume: str) -> pl.Expr:
    return pl.col(price) * pl.col(volume)


def liquidity_frame(universe: pl.DataFrame) -> pl.DataFrame:
    """Padded price/volume/market-cap history behind the liquidity signals."""
    start, end = date_range(universe)
    return load_liquidity_history(start, end)
