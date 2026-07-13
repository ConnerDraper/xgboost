"""Experiment configuration. No logic; imports nothing from the rest of the package."""

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BYU_EMAIL = "connerd4@byu.edu"

# sf_quant data environment (supercomputer paths)
DATA_ROOT = "/home/connerd4"
DATABASE = "research"


@dataclass(frozen=True)
class DataConfig:
    start: dt.date
    end: dt.date

    @property
    def years(self) -> list[int]:
        """Calendar years covered — folds and job arrays derive from this,
        so array sizes are known at submit time without touching data."""
        return list(range(self.start.year, self.end.year + 1))


@dataclass(frozen=True)
class FeatureConfig:
    """Shape of model inputs and targets.

    lookback_days=1, horizon_days=1 is experiment 2 (daily features,
    next-day target). lookback_days=W>1, horizon_days=H>1 is experiment 3.
    """

    lookback_days: int = 1
    horizon_days: int = 1


@dataclass(frozen=True)
class WalkForwardConfig:
    train_years: int = 5
    validation_years: int = 1
    test_years: int = 1
    purge_days: int = 5  # must be >= FeatureConfig.horizon_days


@dataclass(frozen=True)
class BacktestConfig:
    gamma: float = 100.0


@dataclass(frozen=True)
class SlurmConfig:
    cpus: int = 4
    mem: str = "16G"
    time: str = "01:00:00"
    mail_type: str = "END,FAIL"
    max_concurrent: int = 20  # caps simultaneous array tasks (--array=0-N%cap)


# Starting point per the research spec; tune on validation folds, then freeze.
XGB_PARAMS: dict = {
    "objective": "reg:squarederror",
    "max_depth": 4,
    "learning_rate": 0.03,
    "n_estimators": 1000,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "min_child_weight": 100,
    "reg_lambda": 5,
    "early_stopping_rounds": 50,
}
