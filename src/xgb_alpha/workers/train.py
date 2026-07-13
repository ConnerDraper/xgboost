"""Worker: train one walk-forward fold (one SLURM array task per fold).

Folds are recomputed deterministically from the experiment config, so
--fold N here means exactly the fold the submit command counted.
Writes output/<experiment>/alphas/fold_<N>.parquet.
"""

import argparse
import json

import polars as pl

from ..experiments import EXPERIMENTS, ExperimentSpec
from ..walkforward import generate_folds, run_fold


def run(spec: ExperimentSpec, fold_index: int) -> None:
    df = pl.read_parquet(spec.dataset_path)
    feature_names = json.loads(spec.feature_names_path.read_text())

    folds = generate_folds(spec.data.years, spec.walkforward)
    fold = folds[fold_index]
    print(f"Fold {fold_index}: train={fold.train_years} val={fold.validation_years} test={fold.test_years}")

    model, alphas = run_fold(
        df, fold, lambda: spec.make_model(feature_names), spec.walkforward
    )
    spec.alphas_dir.mkdir(parents=True, exist_ok=True)
    out = spec.alphas_dir / f"fold_{fold_index}.parquet"
    alphas.write_parquet(out)
    print(f"Wrote {alphas.height} alphas -> {out}")

    if hasattr(model, "feature_importance"):
        spec.importance_dir.mkdir(parents=True, exist_ok=True)
        model.feature_importance().write_csv(
            spec.importance_dir / f"fold_{fold_index}.csv"
        )

    diagnostics = {
        "fold": fold_index,
        "train_years": fold.train_years,
        "validation_years": fold.validation_years,
        "test_years": fold.test_years,
        "alpha_rows": alphas.height,
        **(getattr(model, "fit_info", None) or {}),
    }
    spec.diagnostics_dir.mkdir(parents=True, exist_ok=True)
    (spec.diagnostics_dir / f"fold_{fold_index}.json").write_text(
        json.dumps(diagnostics, indent=2)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()
    run(EXPERIMENTS[args.experiment], args.fold)


if __name__ == "__main__":
    main()
