"""Configuration types and the loader for config.toml.

No tunable values live here — config.toml is the single place to edit them.
This module only declares their shapes and reads them once at import.
"""

import datetime as dt
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"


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
    """Shape of model inputs and targets. See [features] in config.toml."""

    horizon_days: int = 1
    winsor_sigma: float = 3.0
    zscore_target: bool = True


@dataclass(frozen=True)
class SampleWeightConfig:
    """Exponential recency weighting of training rows, in trading days.

    None means equal weighting. See [sample_weights] in config.toml for the
    effective-sample-size table behind the default.
    """

    half_life_days: int | None = 504


@dataclass(frozen=True)
class WalkForwardConfig:
    train_years: int = 5
    validation_years: int = 1
    test_years: int = 1
    purge_days: int = 5  # must be >= FeatureConfig.horizon_days


@dataclass(frozen=True)
class BacktestConfig:
    gamma: float = 100.0
    target_active_risk: float | None = 0.05


@dataclass(frozen=True)
class SlurmConfig:
    cpus: int = 4
    mem: str = "16G"
    time: str = "01:00:00"
    mail_type: str = "END,FAIL"
    max_concurrent: int = 20  # caps simultaneous array tasks (--array=0-N%cap)


@dataclass(frozen=True)
class EqualWeightConfig:
    """The assumed IC behind the parameter-free baseline. See [equal_weight]."""

    ic: float = 0.05


@dataclass(frozen=True)
class LinearConfig:
    """Ridge strength for the ``linear_reg`` variant. See [linear]."""

    ridge_frac: float = 0.0


@dataclass(frozen=True)
class XGBConfig:
    """XGBoost hyperparameters, split by how they are applied.

    ``params`` goes straight to XGBRegressor. The two fracs cannot: they are in
    sum-over-leaf units, so XGBAlpha resolves them against total training weight
    at fit time.
    """

    params: dict = field(default_factory=dict)
    min_child_weight_frac: float = 0.0
    reg_lambda_frac: float = 0.0


@dataclass(frozen=True)
class Config:
    data: DataConfig
    features: FeatureConfig
    walkforward: WalkForwardConfig
    backtest: BacktestConfig
    sample_weights: SampleWeightConfig
    equal_weight: EqualWeightConfig
    linear: LinearConfig
    xgb: XGBConfig
    xgb_noreg: XGBConfig
    slurm: dict[str, SlurmConfig]
    data_root: str
    database: str
    email: str


def _slurm(stage: dict, shared: dict) -> SlurmConfig:
    return SlurmConfig(
        cpus=stage["cpus"],
        mem=stage["mem"],
        time=stage["time"],
        mail_type=shared.get("mail_type", "END,FAIL"),
        max_concurrent=shared.get("max_concurrent", 20),
    )


def load(path: Path = CONFIG_PATH) -> Config:
    """Read config.toml. Raises rather than falling back to defaults — a typo in
    a key should stop the run, not silently change what it does."""
    if not path.exists():
        raise SystemExit(f"Missing config file: {path}")
    raw = tomllib.loads(path.read_text())

    environment = raw["environment"]
    slurm_raw = raw["slurm"]
    stages = ("prepare", "train", "backtest", "summarize")
    backtest = raw["backtest"]

    return Config(
        data=DataConfig(**raw["data"]),
        features=FeatureConfig(**raw["features"]),
        walkforward=WalkForwardConfig(**raw["walkforward"]),
        # A commented-out target_active_risk means fixed gamma; likewise a
        # commented-out half_life_days means equal weighting.
        backtest=BacktestConfig(
            gamma=backtest["gamma"],
            target_active_risk=backtest.get("target_active_risk"),
        ),
        sample_weights=SampleWeightConfig(
            half_life_days=raw["sample_weights"].get("half_life_days")
        ),
        equal_weight=EqualWeightConfig(ic=raw["equal_weight"]["ic"]),
        linear=LinearConfig(ridge_frac=raw["linear"]["ridge_frac"]),
        xgb=XGBConfig(
            params=raw["xgb"]["params"],
            min_child_weight_frac=raw["xgb"]["min_child_weight_frac"],
            reg_lambda_frac=raw["xgb"]["reg_lambda_frac"],
        ),
        xgb_noreg=XGBConfig(
            params=raw["xgb_noreg"]["params"],
            min_child_weight_frac=raw["xgb_noreg"]["min_child_weight_frac"],
            reg_lambda_frac=raw["xgb_noreg"]["reg_lambda_frac"],
        ),
        slurm={s: _slurm(slurm_raw[s], slurm_raw) for s in stages},
        data_root=environment["data_root"],
        database=environment["database"],
        email=environment["email"],
    )


CONFIG = load()

# Module-level aliases for the boundary modules that need bare values.
DATA_ROOT = CONFIG.data_root
DATABASE = CONFIG.database
BYU_EMAIL = CONFIG.email
