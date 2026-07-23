# xgb-alpha

Does XGBoost produce a better return forecast (μ) than the fund's Grinold–Kahn
baseline — and how much of any edge is nonlinearity rather than just fitting?
Five models, one dataset, one report. Covariance is BARRA throughout; all
infrastructure via `sf-quant`.

## Models

Every model is fit on the same features, the same target, the same walk-forward
folds, and is backtested at the same target active risk. They differ only in how
they map signal z-scores to alpha, so the comparison isolates exactly that.

| Model | μ (alpha) | Fitted |
|-------|-----------|--------|
| `equal_weight` | mean over signals of `IC × σ_idio × z`, `IC = 0.05` fixed | nothing |
| `linear_reg` | recency-weighted ridge on the z-scores | k coefficients |
| `linear` | recency-weighted OLS on the z-scores | k coefficients |
| `xgb` | pooled gradient-boosted trees, heavily regularized | trees |
| `xgb_noreg` | the same trees with the regularization removed | trees |

`equal_weight` is the fund's production baseline and the floor. It fits nothing,
so if the fitted models cannot beat it, that is the answer to the research
question rather than a bug to fix. Note what its `IC` does and does not do: one
shared IC and the `1/N` of the mean are global constants, which the risk-targeted
optimizer removes, so what the formula actually contributes over a plain z-score
average is the per-name multiply by specific risk.

Each `_reg`/plain pair shares its recency weighting and differs only in shrinkage
across signals, so every step isolates one thing: `equal_weight` → `linear*` is
the value of fitting at all, `linear` → `linear_reg` and `xgb_noreg` → `xgb` the
value of regularization, and `linear*` → `xgb*` the value of nonlinearity.
`models.md` carries the full spec.

## Configuration

Every tunable parameter lives in **`config.toml`** — dates, horizon, winsor
level, walk-forward shape, purge, target active risk, recency half-life, all
XGBoost hyperparameters, and the SLURM resources per stage. `config.py` only
declares their types and reads the file once at import; no tunable value is
hard-coded in Python.

Unknown or misspelled keys raise rather than silently falling back to a default,
so a typo stops the run instead of quietly changing what it does.
`uv run xgb-alpha submit --dry-run` is the cheapest way to confirm a change
parses — it reads no data.

```bash
uv sync

# Queue the whole pipeline on the supercomputer (returns in seconds):
uv run xgb-alpha submit

# Inspect the sbatch scripts without submitting:
uv run xgb-alpha submit --dry-run

# A subset of models (default: all five):
uv run xgb-alpha submit --models equal_weight,linear

# Or run in-process for debugging / small date ranges:
uv run xgb-alpha run --models equal_weight

# Rebuild the table and chart from existing weights:
uv run xgb-alpha summarize

# Show queued/running jobs:
uv run xgb-alpha status
```

`submit` queues a four-stage SLURM DAG chained with `--dependency=afterok`:
**prepare** (build the one dataset) → **train** (array, one task per model ×
fold) → **backtest** (array, one MVO task per model × year) → **summarize** (the
report). Model, fold and year counts derive from config alone, so submission
reads no data — you can log off immediately; SLURM emails on completion or
failure. Monitor with `squeue --me`; job logs land in `output/logs/`.

## Output

One dataset, one output tree, one table, one chart:

```
output/
  dataset.parquet                   # model-ready frame (prepare)
  feature_names.json                # (prepare)
  signal_ic.csv                     # per-signal rank IC vs declared direction (prepare)
  alphas/<model>/fold_*.parquet     # out-of-sample μ per fold (train)
  diagnostics/<model>/fold_*.json   # fit info, coefficients/ICs/feature gain (train)
  weights/<model>/<year>.parquet    # optimal weights + realized active risk (backtest)
  summary.csv                       # THE table — one row per model (summarize)
  comparison.png                    # THE chart — one line per model (summarize)
  logs/                             # SLURM stdout/stderr per task
```

`summary.csv` carries mean/vol/total return, Sharpe, max drawdown, turnover,
mean forward rank IC, IC IR, and **realized active risk** — the last being the
evidence that every model really did run at the same tracking error, so the
Sharpes are comparable rather than assumed to be.

`comparison.png` plots cumulative **log** returns, so a given percentage move
covers the same vertical distance wherever it lands on the curve and models that
have drifted apart stay comparable by eye. That transform is presentation-only —
every statistic in `summary.csv` is computed from simple returns.

Alphas are persisted, so you can iterate on the backtest without retraining.

## Signals

All signals come from BARRA data via `sf-quant`. Windows are in trading days
(5/21/63/252 ≈ 1w/1m/3m/12m); momentum values are cumulative log returns.

Signals are stored in their **natural direction** and carry a `direction` field
of +1 or −1, applied once in `compute_signals`. Never negate inside a signal
module. Direction exists because the equal-weight baseline is only coherent if
every input points the same way — averaging z-scores whose signs disagree
cancels real edge. The fitted models learn signs regardless.

`mean IC` and `t` below are the mean daily forward rank IC and its t-statistic,
**measured over 2010–2015 only** — see [Setting direction](#setting-direction).

| Signal | Definition | dir | mean IC | t |
|--------|------------|-----|--------|---|
| `momentum_st` | Return over t-0 to t-3m | +1 | 0.0061 | 2.07 |
| `momentum_mt` | Return over t-3 to t-12m | +1 | 0.0154 | 5.59 |
| `reversal_1w` | Return over t-0 to t-1w | −1 | 0.0119 | 4.57 |
| `reversal_st` | Return over t-0 to t-1m | −1 | 0.0036 | 1.31 |
| `long_term_reversal` | BARRA LTREVRSL exposure (past multi-year loser) | −1 | 0.0056 | 4.33 |
| `high_52w` | Total-return index / its trailing 252-day max | +1 | 0.0180 | 4.73 |
| `factor_momentum_style` | Vol-scaled 11-1m TS momentum on 16 style factors × exposures | +1 | 0.0100 | 3.66 |
| `factor_momentum_ind_st` | Vol-scaled 0-3m momentum on 59 industry factors, z-scored across industries, × exposures | +1 | 0.0010 | 0.37 |
| `factor_momentum_ind_mt` | Same, 3-12m window | +1 | 0.0032 | 1.17 |
| `idio_vol` | 3m rolling std of BARRA specific returns | −1 | 0.0269 | 6.96 |
| `idio_momentum_st` | Specific return over t-0 to t-3m | +1 | 0.0047 | 3.09 |
| `idio_momentum_mt` | Specific return over t-3 to t-12m | +1 | 0.0121 | 7.83 |
| `size` | log(market cap) | +1 | 0.0210 | 5.29 |
| `value` | BARRA VALUE exposure (book-to-price) | +1 | −0.0010 | −0.39 |
| `earnings_yield` | BARRA EARNYILD exposure | +1 | 0.0189 | 7.79 |
| `dividend_yield` | Realized dividend yield | +1 | 0.0158 | 5.27 |
| `quality` | BARRA PROFIT exposure (profitability) | +1 | 0.0057 | 2.93 |
| `market_beta` | BARRA historical beta | −1 | 0.0133 | 2.46 |
| `total_vol` | BARRA predicted total risk | −1 | 0.0288 | 6.01 |
| `turnover` | log(60d dollar volume / market cap) | −1 | 0.0017 | 0.58 |
| `illiquidity` | log(21d mean of \|return\| / dollar volume) — Amihud | −1 | 0.0209 | 5.00 |

### Setting direction

Directions start from theory. Three were then overturned by measurement, all
with |t| > 4 — far outside noise:

| Signal | Theory says | Data says | Now reads as |
|--------|-------------|-----------|--------------|
| `size` | small-cap premium (−1) | large caps won, t = +5.29 | large-cap tilt (+1) |
| `illiquidity` | illiquidity premium (+1) | liquid names won, t = −5.00 | liquidity premium (−1) |
| `long_term_reversal` | De Bondt–Thaler reversal (+1) | winners kept winning, t = −4.33 | long-horizon momentum (−1) |

None of this is surprising: the size premium has been weak since the 1980s, the
Amihud effect is a micro-cap phenomenon and this universe is large-cap tilted.

**These were measured on 2010–2015 only, which strictly precedes the first test
year (2016).** Setting directions from any part of the test window would make
the backtest no longer out-of-sample with respect to signal orientation. If you
re-measure, re-measure on the pre-test window.

Two caveats worth carrying:

- `size` and `illiquidity` are near-duplicates here (IC 0.0210 vs 0.0209,
  t 5.29 vs 5.00). They are close to the same bet, which `equal_weight`
  double-counts; the fitted models handle the collinearity themselves.
- Five signals are flat at |t| < 2 (`reversal_st`, `factor_momentum_ind_mt`,
  `turnover`, `factor_momentum_ind_st`, `value`). They are kept deliberately —
  `linear_reg` and `xgb` shrink useless features on their own, and dropping on
  measured IC is a mild form of selection even when done on pre-test data.
  `value`'s negative sign is noise, not evidence (t = −0.39).

`prepare` writes `signal_ic.csv`, the same diagnostic recomputed over whatever
window the run covers. It is purely diagnostic — nothing consumes it, so it
cannot leak into a fit.

### Adding signals

1. Copy `signals/_template.py` to `signals/<name>.py` and implement it.
2. Register it in the `SIGNALS` list in `signals/__init__.py`.

Return raw values in their natural direction; the sign flip and the winsorized
cross-sectional z-score are both applied downstream.

## Normalization, target and sample weighting

**Features.** Winsorized cross-sectional z-score per date: score on
median/MAD, clip to ±3, then standardize the clipped values. The robust first
pass matters — with mean/std, one extreme value inflates the std enough that its
own score lands inside the clip bound and the winsorization silently does
nothing.

**Target.** The forward return is standardized across assets within each date.
That makes alpha a score rather than an expected return, stops high-volatility
years from dominating squared-error loss, aligns the fitted objective with the
rank IC the models are judged on, and puts XGBoost's regularization constants on
an interpretable scale. Alpha scale is irrelevant downstream because the
backtest calibrates γ per date to a common tracking error.

**Sample weights.** Training rows decay exponentially by trading date,
`w = 0.5 ** (age / half_life)`, normalized to mean 1. Over the 5-year (1260-day)
window:

| half-life | ESS | oldest/newest |
|-----------|-----|---------------|
| 252 (1y) | 54% | 0.031 |
| **504 (2y)** | **81%** | **0.177** |
| 756 (3y) | 90% | 0.315 |
| 1260 (5y) | 96% | 0.500 |

504 is the default: meaningful adaptivity for 19% of the effective sample. Below
252 a 5-year window collapses into roughly a 1-year one, which is reckless for
signals whose rank IC is ~0.02. Weighting is by *date*, not row — the universe
grows over time, so a per-row decay would double-count that tilt. Normalizing to
mean 1 keeps XGBoost's `min_child_weight`, a sum of hessians, meaningful.

`equal_weight` fits nothing and is deliberately unaffected.

## Regularizing XGBoost

`min_child_weight` and `reg_lambda` are in **sum-over-leaf** units: a leaf value
is `-G / (H + reg_lambda)` where `H` is the leaf's weighted row count. Training
folds hold ~3.8M rows, so a leaf holds hundreds of thousands — a literal
`reg_lambda` of 5 shrinks it by 0.002% and a `min_child_weight` of 100 can never
bind. **As constants they are inert at this scale.** They are therefore
expressed as fractions of total training weight (`min_child_weight_frac` and
`reg_lambda_frac` under `[xgb]` in `config.toml`) and resolved to absolutes at
fit time, with the resolved values logged to the fold's diagnostics JSON so it is
checkable whether they actually bound. `linear_reg`'s `ridge_frac` is scaled the
same way and for the same reason.

The levers that bind, in order: `max_depth=3`, then `learning_rate` +
`early_stopping_rounds` against a held-out validation year, then
`subsample`/`colsample_*`, then the two above. `reg_alpha` and `gamma` are
deliberately 0 — both are absolute thresholds in the same units, and with a
z-scored target the leaf values are ~0.01–0.05, so any appreciable `reg_alpha`
zeroes every leaf.

`xgb_noreg` switches all of it off — depth 10, no subsampling, no shrinkage, no
early stopping — as the foil that shows whether any of the above is earning its
keep. It is a control, not a candidate.

## Structure

```
config.toml        # every tunable parameter — edit here, not in Python
src/xgb_alpha/
  config.py        # config types + the config.toml loader (no values of its own)
  spec.py          # RunSpec: the single run definition + artifact paths
  data.py          # sf_quant boundary: universe, padded return/liquidity history
  signals/         # one module per signal + registry (name, compute, direction)
  features/        # pure polars: winsorized z-score, targets, recency weights
  models/          # AlphaModel protocol + the five models + registry
  walkforward.py   # calendar-year folds, purge gap, retrain loop
  pipeline.py      # universe + signals -> model-ready frame; signal IC diagnostic
  portfolio.py     # sf_quant boundary: risk-targeted MVO backtest
  evaluation.py    # sf_quant boundary: the one table + the one chart
  slurm.py         # cluster boundary: sbatch generation + submission
  workers/         # compute-node CLIs: prepare, train, backtest, summarize
  cli.py           # xgb-alpha run | submit | summarize | status
```

Dependency rules: `features/` and `models/` are pure (no I/O); `sf_quant` is
only imported in `data.py`, `portfolio.py`, and `evaluation.py`; SLURM is only
touched in `slurm.py`; `walkforward.py` depends only on the `AlphaModel`
protocol. Workers are thin composition roots that do one unit of work and write
one artifact.

## Tests

```bash
uv run pytest
```

`test_alignment.py` pins the leakage guard: the backtester pays a portfolio the
return on the *same* date as its weights, which is look-ahead, so
`evaluation.to_tradeable` shifts each date forward one trading day before
harvesting. `test_cross_section.py` pins the winsorization actually clipping,
`test_sample_weights.py` the ESS table above, and `test_models.py` that each
model recovers a known synthetic answer.
