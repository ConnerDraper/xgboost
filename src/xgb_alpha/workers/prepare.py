"""Worker: build and persist the model-ready dataset (single job).

Writes output/dataset.parquet and feature_names.json — the inputs every
downstream train/backtest task reads — plus signal_ic.csv, the check on the
a priori signal directions.
"""

import argparse
import json

from ..data import load_universe
from ..log import log
from ..pipeline import build_dataset, signal_ic_table
from ..spec import RUN, RunSpec


def run(spec: RunSpec) -> None:
    log("prepare starting")
    universe = load_universe(spec.data)
    df, feature_names = build_dataset(universe, spec.features)
    log(f"dataset built: {df.height} rows x {df.width} cols, {len(feature_names)} features")

    spec.output_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(spec.dataset_path)
    spec.feature_names_path.write_text(json.dumps(feature_names))
    log(f"wrote {spec.dataset_path}")

    log("computing per-signal rank IC (direction check)")
    ic_table = signal_ic_table(df, feature_names)
    ic_table.write_csv(spec.signal_ic_path)
    print("\n=== Signal rank IC vs declared direction ===")
    print(ic_table)

    negative = ic_table.filter(ic_table["mean_rank_ic"] < 0)
    if not negative.is_empty():
        log(
            "WARNING: negative IC after direction adjustment for "
            f"{negative.get_column('signal').to_list()} — either the a priori "
            "sign is wrong or the signal has no edge over this sample"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run(RUN)


if __name__ == "__main__":
    main()
