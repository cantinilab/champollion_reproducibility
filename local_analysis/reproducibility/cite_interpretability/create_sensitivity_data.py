"""Save CITE bridge-size sensitivity datasets with a fixed original test split.

Fractions apply to the original training bridge, stratified by celltype. Each
type contributes ceil(fraction * original_type_train_count) cells, using one
seeded permutation per type so that training subsets are nested. Preprocessing
and feature sets are preserved. Use the same bridge for fitting A and correlation.

Defaults are resolved relative to this script, independently of the working
directory. Outputs are named sensitivity_A_<percentage>pct.h5mu to distinguish
them from the benchmark split_<fraction> datasets (for example, sensitivity_A_5pct.h5mu).
The sampling seed is recorded in each dataset's metadata.
"""

import argparse
from decimal import Decimal
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd


ROOT_FOLDER = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    ROOT_FOLDER / "exp_results/from_jz/cite_opp/case_study_grid_v3/data_processed.h5mu"
)
DEFAULT_OUTPUT_DIR = ROOT_FOLDER / "data/cite_opp"
DEFAULT_FRACTIONS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.0)


def output_filename(fraction):
    percentage = (Decimal(str(float(fraction))) * 100).normalize()
    return f"sensitivity_A_{percentage:f}pct.h5mu"


def create_sensitivity_data(
    input_path=DEFAULT_INPUT,
    output_dir=DEFAULT_OUTPUT_DIR,
    fractions=DEFAULT_FRACTIONS,
    seed=333,
    overwrite=False,
):
    """Write one subset at a time and return its cell-count summary."""
    fractions = np.asarray(fractions, dtype=float)
    if (
        fractions.ndim != 1
        or fractions.size == 0
        or not np.isfinite(fractions).all()
        or np.any((fractions <= 0) | (fractions > 1))
        or np.unique(fractions).size != fractions.size
    ):
        raise ValueError("fractions must be a non-empty list of unique values in (0, 1].")
    fractions = np.sort(fractions)
    rng = np.random.default_rng(seed)
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_paths = [output_dir / output_filename(fraction) for fraction in fractions]
    if any(path.resolve() == input_path for path in output_paths):
        raise ValueError("An output path would overwrite the source dataset.")
    existing_paths = [path for path in output_paths if path.exists()]
    if existing_paths and not overwrite:
        raise FileExistsError(
            "Output files already exist; use --overwrite to replace them:\n"
            + "\n".join(str(path) for path in existing_paths)
        )

    print(f"Loading {input_path}", flush=True)
    mdata = md.read_h5mu(input_path)
    modalities = ("rna", "adt")
    stratify_key = "celltype"
    paired_mask = mdata.obs["paired_mask"]
    if not mdata.obs_names.is_unique:
        raise ValueError("Cell names must be unique.")
    if not pd.api.types.is_bool_dtype(paired_mask) or paired_mask.isna().any():
        raise ValueError("paired_mask must contain non-missing boolean values.")
    for modality in modalities:
        if not mdata[modality].obs_names.equals(mdata.obs_names):
            raise ValueError(f"Expected aligned, fully paired {modality} observations.")

    train_mask = paired_mask.to_numpy(copy=True)
    test_mask = ~train_mask
    train_indices = np.flatnonzero(train_mask)
    test_obs_names = mdata.obs_names[test_mask].copy()
    n_train_original = len(train_indices)
    if n_train_original < 2 or len(test_obs_names) == 0:
        raise ValueError("Expected at least two original training cells and a nonempty test split.")
    train_celltypes = mdata.obs.iloc[train_indices][stratify_key]
    if train_celltypes.isna().any():
        raise ValueError(f"Training cells must have non-missing {stratify_key} labels.")

    # Use the notebook's observed-type order and one permutation per type.
    shuffled_train_indices_by_celltype = {
        celltype: rng.permutation(train_indices[(train_celltypes == celltype).to_numpy()])
        for celltype in train_celltypes.unique()
    }
    original_train_counts = pd.Series(
        {celltype: len(indices) for celltype, indices in shuffled_train_indices_by_celltype.items()},
        name="original_train",
        dtype=int,
    ).rename_axis(stratify_key)
    train_counts_by_fraction = pd.DataFrame({
        float(fraction): np.ceil(fraction * original_train_counts).astype(int)
        for fraction in fractions
    })
    if (train_counts_by_fraction.sum(axis=0) < 2).any():
        raise ValueError("Each fraction must retain at least two cells for correlation.")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    previous_train_names = set()
    for fraction, output_path in zip(fractions, output_paths):
        selected_indices = np.concatenate([
            indices[:train_counts_by_fraction.loc[celltype, fraction]]
            for celltype, indices in shuffled_train_indices_by_celltype.items()
        ])
        # Remove unused training cells; keep every original test cell and its order.
        keep_mask = test_mask.copy()
        keep_mask[selected_indices] = True
        subset = mdata[keep_mask].copy()
        subset_train_mask = subset.obs["paired_mask"].to_numpy()
        train_names = subset.obs_names[subset_train_mask]
        actual_celltype_counts = subset.obs.loc[train_names, stratify_key].value_counts().reindex(
            original_train_counts.index, fill_value=0,
        )

        assert subset.obs_names[~subset_train_mask].equals(test_obs_names)
        assert train_names.isin(mdata.obs_names[train_mask]).all()
        assert len(train_names) == train_counts_by_fraction[fraction].sum()
        np.testing.assert_array_equal(
            actual_celltype_counts.to_numpy(), train_counts_by_fraction[fraction].to_numpy(),
        )
        assert previous_train_names.issubset(set(train_names))
        previous_train_names = set(train_names)
        for modality in modalities:
            assert subset[modality].obs_names.equals(subset.obs_names)
            assert subset[modality].var_names.equals(mdata[modality].var_names)

        actual_train_fraction = len(train_names) / n_train_original
        subset.uns["bridge_sensitivity"] = {
            "source_path": str(input_path),
            "train_fraction": float(fraction),
            "actual_train_fraction": actual_train_fraction,
            "seed": int(seed),
            "stratify_key": stratify_key,
            "rounding": "ceil_per_celltype",
            "original_n_train": n_train_original,
            "n_train": len(train_names),
            "n_test": len(test_obs_names),
        }
        subset.write_h5mu(output_path)
        print(f"Saved {output_path} ({len(train_names)} train, {len(test_obs_names)} test)", flush=True)
        summary_rows.append({
            "train_fraction": float(fraction),
            "actual_train_fraction": actual_train_fraction,
            "n_train": len(train_names),
            "n_test": len(test_obs_names),
            "n_total": subset.n_obs,
            "filename": output_path.name,
        })
        # Avoid retaining copies of every fraction's expression matrices in RAM.
        del subset

    summary = pd.DataFrame(summary_rows).set_index("train_fraction")
    print("\nSaved dataset summary:")
    print(summary.to_string())
    print("\nTraining cells per cell type (counts rounded up):")
    print(pd.concat([original_train_counts, train_counts_by_fraction], axis=1).to_string())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Processed source .h5mu file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Destination directory.")
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=DEFAULT_FRACTIONS,
        help="Fractions of the original training bridge (default: 0.05 0.10 0.25 0.50 0.75 1.0).",
    )
    parser.add_argument("--seed", type=int, default=333, help="Subsampling seed (default: 333).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing sensitivity files.")
    args = parser.parse_args()
    create_sensitivity_data(args.input, args.output_dir, args.fractions, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
