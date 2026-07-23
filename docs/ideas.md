1. Use purged k-fold validation

2. Compare against black-litterman and signal MVO

3. Use synthetic data to make training more robust
    Implement this alongside some clever train/validation/test split
    Similar to whatever was done in that diffusion paper and whatever more may be done in other papers

4. Covariance matrix treatment (over EWMA time)
    i. No regularization (default)
    ii. Ledoit-wolf regularization 
    iii. ML-based methods?
    iv. Ledoit-Wolf substitutions?
    v. Synthetic data-based solutions?

5. Deliberately sampling and training models across many vol. regimes
    Inferior to purged k-fold validation?
    Or even generating synthetic data to be trained upon for high-volatility regimes
    This allows our models to always understand volatility clustering and how the signals perform during recessions
    Or even some level of `importance sampling` where we prioritize high-volatility and also more recent events