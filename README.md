# xgb-alpha

Does XGBoost produce a better return forecast (μ) than the Grinold alpha
formula? Three experiments, one variable changed per step. Covariance is
BARRA throughout; all infrastructure via `sf-quant`.

## Experiments

| # | μ (alpha) | Features | Target |
|---|-----------|----------|--------|
| 1 | Grinold: IC × σ_idio × z | k signals, z-scored | — |
| 2 | XGBoost | k signals, z-scored, daily | next-day return |
| 3 | XGBoost | k × W lagged signals | H-day forward cum. return |

```bash
uv sync

# Queue the whole pipeline on the supercomputer (returns in seconds):
uv run xgb-alpha submit exp2_xgb_daily

# Inspect the sbatch scripts without submitting:
uv run xgb-alpha submit exp2_xgb_daily --dry-run

# Or run in-process for debugging / small date ranges:
uv run xgb-alpha run exp2_xgb_daily

# Recompute performance tables + charts from existing weights:
uv run xgb-alpha summarize exp2_xgb_daily

# Cross-experiment report (combined chart, summary, ICs, alpha correlation):
uv run xgb-alpha compare

# Show queued/running jobs (optionally for one experiment):
uv run xgb-alpha status exp2_xgb_daily
```

`submit` queues a four-stage SLURM DAG chained with `--dependency=afterok`:
**prepare** (build dataset) → **train** (array job, one task per walk-forward
fold) → **backtest** (array job, one MVO task per out-of-sample year) →
**summarize** (performance tables). Fold counts and years are derived from
config alone, so submission reads no data — you can log off immediately (no
`nohup` needed); SLURM emails on completion or failure. Monitor with
`squeue --me`; job logs land in `output/<experiment>/logs/`.

Each experiment writes under `output/<experiment>/`:

```
dataset.parquet          # model-ready frame (prepare)
alphas/fold_*.parquet    # out-of-sample μ per fold (train)
importance/fold_*.csv    # XGBoost feature importance per fold (train)
diagnostics/fold_*.json  # fold years, row counts, best iteration (train)
weights/<year>.parquet   # optimal weights per year (backtest)
tables/*.csv             # Sharpe / drawdown / turnover / alpha ICs (summarize)
charts/*.png             # cumulative returns, drawdown, IC, importance (summarize)
logs/                    # SLURM stdout/stderr per task
```

`xgb-alpha compare` writes the cross-experiment report to `output/comparison/`:
combined cumulative-returns chart, returns and IC summary tables, and the
pairwise alpha rank-correlation matrix (heatmap + CSV) showing whether the
XGBoost models make the same bets as Grinold or different ones.

Alphas are persisted so you can iterate on the backtest side without
retraining.

## Signals

All signals are computed from BARRA data via `sf-quant`. Windows are in
trading days (21/63/252 ≈ 1/3/12 months); momentum values are cumulative
log returns.

| Signal | Definition |
|--------|------------|
| `momentum_st` | Return over t-0 to t-3m |
| `momentum_mt` | Return over t-3 to t-12m |
| `reversal_st` | −(return over t-0 to t-1m) |
| `factor_momentum_style` | Vol-scaled 11-1m TS momentum on 16 BARRA style factors × exposures |
| `factor_momentum_ind_st` | Vol-scaled 0-3m momentum on 59 industry factors, z-scored across industries, × exposures |
| `factor_momentum_ind_mt` | Same, 3-12m window |
| `idio_vol` | 3m rolling std of BARRA specific returns |
| `idio_momentum_st` | Specific return over t-0 to t-3m |
| `idio_momentum_mt` | Specific return over t-3 to t-12m |
| `size` | log(market cap) |
| `value` | BARRA VALUE exposure (book-to-price) |
| `quality` | BARRA PROFIT exposure (profitability) |
| `market_beta` | BARRA historical beta |

Signals are stored raw — premia with negative expected ICs (size, idio_vol,
market_beta) are not pre-negated; the Grinold IC fit and XGBoost learn signs
from training data. Only `reversal_st` is negated, by convention.

## Adding signals

Each signal lives in its own module under `src/xgb_alpha/signals/`:

1. Copy `signals/_template.py` to `signals/<name>.py` and implement it.
2. Register it in the `SIGNALS` list in `signals/__init__.py`.

Signals return raw values; cross-sectional z-scoring is applied downstream.

## Structure

```
src/xgb_alpha/
  config.py        # experiment knobs (dates, W, H, purge, XGB params, gamma, SLURM)
  data.py          # sf_quant boundary: load universe
  signals/         # one module per signal + registry
  features/        # pure polars: z-score, lag stacking, forward targets
  models/          # AlphaModel protocol; Grinold + XGBoost implementations
  walkforward.py   # calendar-year folds, purge gap, retrain loop
  pipeline.py      # universe + signals -> model-ready frame
  portfolio.py     # sf_quant boundary: sequential + parallel backtest
  evaluation.py    # sf_quant boundary: performance tables
  experiments.py   # ExperimentSpec registry: single source of truth per experiment
  slurm.py         # cluster boundary: sbatch generation + submission
  workers/         # compute-node CLIs: prepare, train, backtest, summarize
  cli.py           # xgb-alpha run | submit | summarize
```

Dependency rules: `features/` and `models/` are pure (no I/O); `sf_quant`
is only imported in `data.py`, `portfolio.py`, and `evaluation.py`; SLURM
is only touched in `slurm.py`; `walkforward.py` depends only on the
`AlphaModel` protocol. Workers are thin composition roots that resolve an
`ExperimentSpec` by name, do one unit of work, and write one artifact.
