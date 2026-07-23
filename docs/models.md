# Models

Every model is the same shape: one mapping from signals to alpha.

- **In:** the winsorized cross-sectional z-scores of all signals for stock `i` at
  date `t` (the baseline also reads `specific_risk`).
- **Out:** `alpha` for stock `i` at date `t`.

All five then feed the identical backtest — `ZeroBeta` constraint, gamma
recalibrated per date to a 5% annualized active risk. Because risk is matched,
the absolute scale of any model's alpha is irrelevant; only the cross-sectional
ordering and relative spread reach the portfolio.

Five registry entries, ordered least to most flexible — the order they appear in
`summary.csv` and on `comparison.png`.

## 1. `equal_weight` — the fund baseline

    alpha_{s,i,t} = IC * idio_vol_{i,t} * z_{s,i,t}     for each signal s
    alpha_{i,t}   = mean over s of alpha_{s,i,t}

`IC = 0.05` for every signal, every stock, always (`[equal_weight] ic`). Nothing
is fitted, so there is no recency weighting and no fold-to-fold variation beyond
the signals themselves.

Worth being explicit about what the `IC` does here: one shared IC and the `1/N`
of the mean are both global constants, and the optimizer recalibrates gamma to a
fixed active risk, so neither reaches the portfolio — set `ic` to 0.5 and the
book is identical. What this formula actually adds over a plain z-score average
is the per-name multiply by `idio_vol`: the Grinold–Kahn score-to-residual-return
step. That tilt is the only thing separating it from a naive average. The `IC`
would start to matter if signals were ever given distinct ICs.

## 2–3. `linear_reg` and `linear`

Weighted least squares of the forward-return target on the signal z-scores,
solved through the normal equations:

    alpha_{i,t} = b0 + sum over s of  b_s * z_{s,i,t}

Both train on EWMA-weighted rows: each row is weighted `0.5 ** (age /
half_life)`, `half_life = 504` trading days (~2y), age counted in distinct
trading dates so every name on a date shares a weight. Set in
`[sample_weights]`.

The pair differs **only** in shrinkage across signals, so the comparison isolates
regularization and nothing else:

| | shrinkage |
|---|---|
| `linear_reg` | ridge, `ridge_frac = 1.0` |
| `linear` | none — plain OLS |

`ridge_frac` is a fraction of total training weight, not an absolute: the gram is
a sum over ~3.8M weighted rows, so a literal lambda of 5 would shrink nothing.
Because the features are z-scored, each gram diagonal sits near that same total,
which makes `ridge_frac` read directly as a shrinkage factor of about
`1 / (1 + ridge_frac)` — 1.0 halves the coefficients, 4.0 cuts them to a fifth.
The intercept is never penalized.

## 4–5. `xgb` and `xgb_noreg`

Pooled gradient-boosted trees over all assets, same inputs as the linear pair,
free to express nonlinearity and signal interactions. Same EWMA recency
weighting, same half-life.

Again the pair differs only in regularization:

| | `xgb` | `xgb_noreg` |
|---|---|---|
| `max_depth` | 3 | 10 |
| `learning_rate` | 0.01 | 0.1 |
| `subsample` / `colsample_*` | 0.5 / 0.5 / 0.7 | 1.0 |
| `min_child_weight`, `reg_lambda` | 1% of training weight each | 0 |
| early stopping | 100 rounds on a held-out validation year | none |

`min_child_weight` and `reg_lambda` are set as *fractions of total training
weight* for the same reason ridge is: both are in sum-over-leaf units, so at
~3.8M rows a literal value of 5 is silently inert.

`xgb_noreg` is a deliberate foil, not a candidate — nothing stops it fitting the
noise in a signal whose rank IC is ~0.02. If it does not underperform `xgb` out
of sample, the regularization is not doing what it claims.

## What each comparison buys

- `equal_weight` → `linear*` — the value of fitting the signal weights at all,
  rather than assuming one IC.
- `linear` → `linear_reg`, `xgb_noreg` → `xgb` — the value of regularization,
  measured twice.
- `linear*` → `xgb*` — the value of nonlinearity and interactions.

## Reporting

`summary.csv` carries Sharpe, volatility, total return, max drawdown, turnover,
mean forward rank IC, IC IR and realized active risk — **all computed from simple
returns**.

`comparison.png` plots cumulative **log** returns (`sum of ln(1 + r)`), so a
given percentage move covers the same vertical distance wherever it falls on the
curve and models at different levels stay comparable by eye. The log transform is
presentation-only and touches no statistic.
