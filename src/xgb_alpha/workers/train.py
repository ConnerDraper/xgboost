"""Worker: train one (model, walk-forward fold) pair.

The SLURM train array is flat over models x folds; --task resolves to a pair
the same way the submit command counted them, so array task IDs need no
model names embedded in the sbatch script. Folds are recomputed
deterministically from config.

Writes output/alphas/<model>/fold_<N>.parquet.
"""

import argparse
import json

import polars as pl

from ..log import log
from ..models import MODELS, resolve
from ..spec import RUN, RunSpec
from ..walkforward import generate_folds, run_fold


def task_grid(spec: RunSpec, models: list[str]) -> list[tuple[str, int]]:
    """(model, fold_index) for every train task, in array order."""
    folds = generate_folds(spec.data.years, spec.walkforward)
    return [(model, i) for model in models for i in range(len(folds))]


def run(spec: RunSpec, model_name: str, fold_index: int) -> None:
    log(f"{model_name} fold {fold_index}: loading {spec.dataset_path}")
    df = pl.read_parquet(spec.dataset_path)
    feature_names = json.loads(spec.feature_names_path.read_text())
    log(f"dataset: {df.height} rows x {df.width} cols")

    fold = generate_folds(spec.data.years, spec.walkforward)[fold_index]
    log(
        f"fold {fold_index}: train={fold.train_years} "
        f"val={fold.validation_years} test={fold.test_years}"
    )

    log(f"fitting {model_name}")
    model, alphas = run_fold(
        df,
        fold,
        lambda: MODELS[model_name](feature_names, spec.sample_weights),
        spec.walkforward,
    )
    fit_info = getattr(model, "fit_info", None)
    if fit_info:
        log(f"fit complete: { {k: v for k, v in fit_info.items() if not isinstance(v, dict)} }")

    alphas_dir = spec.alphas_dir(model_name)
    alphas_dir.mkdir(parents=True, exist_ok=True)
    out = alphas_dir / f"fold_{fold_index}.parquet"
    alphas.write_parquet(out)
    log(f"wrote {alphas.height} alphas -> {out}")

    diagnostics_dir = spec.diagnostics_dir(model_name)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    (diagnostics_dir / f"fold_{fold_index}.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "fold": fold_index,
                "train_years": fold.train_years,
                "validation_years": fold.validation_years,
                "test_years": fold.test_years,
                "alpha_rows": alphas.height,
                **(fit_info or {}),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, help="index into the flat model x fold grid")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--models", default="", help="comma-separated, for --task")
    args = parser.parse_args()

    if args.task is not None:
        models = resolve([m for m in args.models.split(",") if m])
        model_name, fold_index = task_grid(RUN, models)[args.task]
    elif args.model is not None and args.fold is not None:
        model_name, fold_index = args.model, args.fold
    else:
        parser.error("pass --task, or both --model and --fold")
    run(RUN, model_name, fold_index)


if __name__ == "__main__":
    main()
