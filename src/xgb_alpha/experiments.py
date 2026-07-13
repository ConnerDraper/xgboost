"""Experiment registry: the single source of truth for each experiment's
configuration, shared by the local runner (cli run) and the SLURM workers.
"""

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import signals
from .config import (
    PROJECT_ROOT,
    XGB_PARAMS,
    BacktestConfig,
    DataConfig,
    FeatureConfig,
    SlurmConfig,
    WalkForwardConfig,
)
from .models.base import AlphaModel
from .models.grinold import GrinoldAlpha
from .models.xgb import XGBAlpha


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    data: DataConfig
    features: FeatureConfig
    walkforward: WalkForwardConfig
    backtest: BacktestConfig
    make_model: Callable[[list[str]], AlphaModel]  # feature_names -> fresh model
    prepare_slurm: SlurmConfig
    train_slurm: SlurmConfig
    backtest_slurm: SlurmConfig
    summarize_slurm: SlurmConfig

    # Artifact layout: everything an experiment produces lives under output/<name>/
    @property
    def output_dir(self) -> Path:
        return PROJECT_ROOT / "output" / self.name

    @property
    def dataset_path(self) -> Path:
        return self.output_dir / "dataset.parquet"

    @property
    def feature_names_path(self) -> Path:
        return self.output_dir / "feature_names.json"

    @property
    def alphas_dir(self) -> Path:
        return self.output_dir / "alphas"

    @property
    def weights_dir(self) -> Path:
        return self.output_dir / "weights"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def charts_dir(self) -> Path:
        return self.output_dir / "charts"

    @property
    def importance_dir(self) -> Path:
        return self.output_dir / "importance"

    @property
    def diagnostics_dir(self) -> Path:
        return self.output_dir / "diagnostics"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"


COMPARISON_DIR = PROJECT_ROOT / "output" / "comparison"


_DATA = DataConfig(start=dt.date(2010, 1, 1), end=dt.date(2024, 12, 31))
_WALKFORWARD = WalkForwardConfig(
    train_years=5, validation_years=1, test_years=1, purge_days=5
)
_BACKTEST = BacktestConfig(gamma=100.0)

_PREPARE_SLURM = SlurmConfig(cpus=4, mem="64G", time="01:00:00")
_BACKTEST_SLURM = SlurmConfig(cpus=8, mem="64G", time="02:00:00")
_SUMMARIZE_SLURM = SlurmConfig(cpus=2, mem="16G", time="00:15:00")


EXPERIMENTS: dict[str, ExperimentSpec] = {
    spec.name: spec
    for spec in [
        ExperimentSpec(
            name="exp1_grinold",
            data=_DATA,
            features=FeatureConfig(lookback_days=1, horizon_days=1),
            walkforward=_WALKFORWARD,
            backtest=_BACKTEST,
            # Grinold works on the raw z-scored signals, never on lag features.
            make_model=lambda feature_names: GrinoldAlpha(signals.signal_names()),
            prepare_slurm=_PREPARE_SLURM,
            train_slurm=SlurmConfig(cpus=4, mem="32G", time="00:30:00"),
            backtest_slurm=_BACKTEST_SLURM,
            summarize_slurm=_SUMMARIZE_SLURM,
        ),
        ExperimentSpec(
            name="exp2_xgb_daily",
            data=_DATA,
            features=FeatureConfig(lookback_days=1, horizon_days=1),
            walkforward=_WALKFORWARD,
            backtest=_BACKTEST,
            make_model=lambda feature_names: XGBAlpha(feature_names, XGB_PARAMS),
            prepare_slurm=_PREPARE_SLURM,
            train_slurm=SlurmConfig(cpus=8, mem="32G", time="02:00:00"),
            backtest_slurm=_BACKTEST_SLURM,
            summarize_slurm=_SUMMARIZE_SLURM,
        ),
        ExperimentSpec(
            name="exp3_xgb_windowed",
            data=_DATA,
            # Tune lookback_days on validation folds (5-20 per the spec);
            # purge_days must stay >= horizon_days.
            features=FeatureConfig(lookback_days=10, horizon_days=5),
            walkforward=_WALKFORWARD,
            backtest=_BACKTEST,
            make_model=lambda feature_names: XGBAlpha(feature_names, XGB_PARAMS),
            prepare_slurm=_PREPARE_SLURM,
            train_slurm=SlurmConfig(cpus=8, mem="64G", time="04:00:00"),
            backtest_slurm=_BACKTEST_SLURM,
            summarize_slurm=_SUMMARIZE_SLURM,
        ),
    ]
}
