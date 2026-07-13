"""Worker: build and persist the model-ready dataset (single job).

Writes output/<experiment>/dataset.parquet and feature_names.json — the
inputs every downstream train/backtest task reads.
"""

import argparse
import json

from ..data import load_universe
from ..experiments import EXPERIMENTS, ExperimentSpec
from ..pipeline import build_dataset


def run(spec: ExperimentSpec) -> None:
    universe = load_universe(spec.data)
    df, feature_names = build_dataset(universe, spec.features)
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(spec.dataset_path)
    spec.feature_names_path.write_text(json.dumps(feature_names))
    print(f"Wrote {df.height} rows, {len(feature_names)} features -> {spec.dataset_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    args = parser.parse_args()
    run(EXPERIMENTS[args.experiment])


if __name__ == "__main__":
    main()
