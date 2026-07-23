"""The run specification: one dataset, one output tree, many models.

Single source of truth shared by the local runner (cli run) and the SLURM
workers. Every model in models.MODELS is fit on the same features, the same
target, the same folds and the same target active risk, so the one summary
table compares models and nothing else.
"""

from dataclasses import dataclass
from pathlib import Path

from .config import (
    CONFIG,
    PROJECT_ROOT,
    BacktestConfig,
    DataConfig,
    FeatureConfig,
    SampleWeightConfig,
    SlurmConfig,
    WalkForwardConfig,
)


@dataclass(frozen=True)
class RunSpec:
    data: DataConfig
    features: FeatureConfig
    walkforward: WalkForwardConfig
    backtest: BacktestConfig
    sample_weights: SampleWeightConfig
    prepare_slurm: SlurmConfig
    train_slurm: SlurmConfig
    backtest_slurm: SlurmConfig
    summarize_slurm: SlurmConfig
    output_dir: Path = PROJECT_ROOT / "output"

    # ── Shared artifacts (one per run) ──────────────────────────────────────
    @property
    def dataset_path(self) -> Path:
        return self.output_dir / "dataset.parquet"

    @property
    def feature_names_path(self) -> Path:
        return self.output_dir / "feature_names.json"

    @property
    def signal_ic_path(self) -> Path:
        return self.output_dir / "signal_ic.csv"

    @property
    def summary_path(self) -> Path:
        """The one table."""
        return self.output_dir / "summary.csv"

    @property
    def chart_path(self) -> Path:
        """The one chart."""
        return self.output_dir / "comparison.png"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    # ── Per-model artifacts ─────────────────────────────────────────────────
    def alphas_dir(self, model: str) -> Path:
        return self.output_dir / "alphas" / model

    def weights_dir(self, model: str) -> Path:
        return self.output_dir / "weights" / model

    def diagnostics_dir(self, model: str) -> Path:
        return self.output_dir / "diagnostics" / model


# Every value comes from config.toml; edit there, not here.
RUN = RunSpec(
    data=CONFIG.data,
    features=CONFIG.features,
    walkforward=CONFIG.walkforward,
    backtest=CONFIG.backtest,
    sample_weights=CONFIG.sample_weights,
    prepare_slurm=CONFIG.slurm["prepare"],
    train_slurm=CONFIG.slurm["train"],
    backtest_slurm=CONFIG.slurm["backtest"],
    summarize_slurm=CONFIG.slurm["summarize"],
)
