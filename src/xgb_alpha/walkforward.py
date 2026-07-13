"""Walk-forward fold generation and the retrain loop.

Depends only on the AlphaModel protocol and polars; knows nothing about
which model it is running. Folds are generated from a plain list of years
so that SLURM array sizes can be derived from config alone, before any
data exists — workers and the submit command compute identical folds.
"""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from .config import WalkForwardConfig
from .models.base import AlphaModel


@dataclass(frozen=True)
class Fold:
    train_years: list[int]
    validation_years: list[int]
    test_years: list[int]


def generate_folds(years: list[int], config: WalkForwardConfig) -> list[Fold]:
    """Rolling calendar-year folds: train N, validate M, test K, step by K."""
    years = sorted(years)
    window = config.train_years + config.validation_years + config.test_years
    folds = []
    for i in range(0, len(years) - window + 1, config.test_years):
        train = years[i : i + config.train_years]
        validation = years[i + config.train_years : i + config.train_years + config.validation_years]
        test = years[i + config.train_years + config.validation_years : i + window]
        folds.append(Fold(train, validation, test))
    return folds


def test_years(folds: list[Fold]) -> list[int]:
    """All out-of-sample years across folds, sorted."""
    return sorted({y for fold in folds for y in fold.test_years})


def _purge_tail(df: pl.DataFrame, purge_days: int) -> pl.DataFrame:
    """Drop the last `purge_days` trading days so forward-looking labels
    never overlap the next window."""
    if purge_days <= 0:
        return df
    days = df.get_column("date").unique().sort()
    if len(days) <= purge_days:
        raise ValueError("purge_days leaves no training data")
    return df.filter(pl.col("date") < days[-purge_days])


def run_fold(
    df: pl.DataFrame,
    fold: Fold,
    model_factory: Callable[[], AlphaModel],
    config: WalkForwardConfig,
) -> tuple[AlphaModel, pl.DataFrame]:
    """Fit a fresh model on one fold and return it with its out-of-sample
    (date, barrid, alpha) predictions."""
    year = pl.col("date").dt.year()
    train = _purge_tail(df.filter(year.is_in(fold.train_years)), config.purge_days)
    validation = _purge_tail(
        df.filter(year.is_in(fold.validation_years)), config.purge_days
    )
    test = df.filter(year.is_in(fold.test_years))
    model = model_factory().fit(train, validation)
    return model, model.predict(test)


def run_walkforward(
    df: pl.DataFrame,
    model_factory: Callable[[], AlphaModel],
    config: WalkForwardConfig,
    years: list[int] | None = None,
) -> pl.DataFrame:
    """Run every fold in-process and concatenate the out-of-sample alphas.

    `years` defaults to the years present in the data; pass config-derived
    years to match what SLURM workers compute.
    """
    if years is None:
        years = df.get_column("date").dt.year().unique().to_list()
    folds = generate_folds(years, config)
    if not folds:
        raise ValueError("Not enough years of data for a single fold")
    return pl.concat(
        run_fold(df, fold, model_factory, config)[1] for fold in folds
    ).sort("date", "barrid")
