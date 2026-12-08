"""Export the PBMC transport plan and UMAP coordinates used by quali_outputs.ipynb.

Only the relevant HDF5 arrays, saved plan, and latent CSVs are read. This module
does not fit integration models or load full expression matrices. The optional
CLI computes the six UMAPs and saves just their plotting arrays.
"""
from pathlib import Path
import hashlib
import argparse
import json
from importlib.metadata import version

import h5py
import numpy as np
import pandas as pd
import yaml


CELLTYPE_NAMES = {
    "CD56 (bright) NK cells": "CD56$^+$ NK",
    "CD56 (dim) NK cells": "CD56$^-$ NK",
    "memory CD4 T cells": "mem CD4",
    "naive CD8 T cells": "naive CD8",
    "classical monocytes": "cMono",
}
SPECS = [
    ("CHAMPOLLION", "final_bench_us_v0", "iot-_gamma[0.01]", 1356, None),
    ("MIDAS", "final_bench_baselines_v0", "run_midas", 7503, "midas"),
    ("Seurat", "final_bench_baselines_v0", "run_seurat", 822, "seurat"),
    ("MultiVI", "final_bench_multivi_scmomat_v1", "run_multivi", 822, "multivi"),
    ("scMoMaT", "final_bench_multivi_scmomat_v1", "run_scmomat", 822, "scmomat"),
    ("scConfluence", "final_bench_scconfluence_v0", "run_scconfluence", 822, "scconfluence"),
]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _obs_column(group, key):
    value = group[key]
    if isinstance(value, h5py.Group):
        codes = value["codes"][:]
        _require((codes >= 0).all(), f"Missing values in {value.name}")
        return value["categories"].asstr()[:][codes]
    return value.asstr()[:] if value.dtype.kind in "SO" else value[:]


def _run_config(group_dir, seed, baseline):
    """Select a genuine run config, never the unspecialized group cfg.yml."""
    matches = []
    for path in sorted((group_dir / "wandb").glob("offline-run-*/files/config.yaml")):
        raw = yaml.safe_load(path.read_text())
        config = {key: value.get("value") if isinstance(value, dict) and "value" in value else value
                  for key, value in raw.items()}
        if (config.get("dataset") != "pbmc_all" or config.get("split_name") != "incomplete"
                or config.get("seed") != seed or config.get("baseline_name") != baseline):
            continue
        if baseline is None and config.get("iOT.problem.gamma") != .01:
            continue
        matches.append((path, config))
    _require(len(matches) == 1,
             f"Expected one run config for {group_dir.name}, seed {seed}, {baseline}; found {len(matches)}")
    path, config = matches[0]
    if baseline is None:
        _require(all(config.get(f"input_choice.{mod}.entry") == "pca" for mod in ["rna", "atac"]),
                 "The original CHAMPOLLION panel requires PCA/PCA.")
    return path, config


def load_inputs(repo_root, experiments_root=None):
    """Return validated arrays and provenance in the original per-cell order."""
    repo = Path(repo_root).resolve()
    data_path = repo / "data/pbmc_all/incomplete.h5mu"
    ids, labels, counts = {}, {}, {}
    with h5py.File(data_path, "r") as data:
        global_ids = _obs_column(data["obs"], "_index")
        global_mask = _obs_column(data["obs"], "paired_mask")
        _require(global_mask.dtype == np.bool_, "paired_mask must be boolean.")
        paired = pd.Series(global_mask, index=global_ids)
        _require(paired.index.is_unique, "Duplicate global cell identifiers.")
        for mod in ["rna", "atac"]:
            group = data[f"mod/{mod}"]
            names = _obs_column(group["obs"], "_index")
            _require(pd.Index(names).is_unique and pd.Index(names).isin(paired.index).all(),
                     f"Invalid {mod} cell identifiers.")
            test = ~paired.loc[names].to_numpy()
            ids[mod] = names[test]
            original_labels = _obs_column(group["obs"], "celltype")[test]
            _require(set(original_labels) == set(CELLTYPE_NAMES),
                     f"Unexpected held-out {mod} cell types.")
            labels[mod] = np.array([CELLTYPE_NAMES[label] for label in original_labels])
            counts[mod] = pd.Series(original_labels).value_counts().to_dict()
            if mod == "rna":
                # Reading this small PCA array avoids loading expression/count layers.
                rna_pca = group["obsm/X_pca"][:][test]
    _require(np.isfinite(rna_pca).all(), "RNA PCA contains nonfinite values.")

    base = (repo / "exp_results/pbmc_all" if experiments_root is None
            else (repo / experiments_root).resolve())
    embeddings, records, files, configs = {}, [], {}, {}
    plan = None
    for method, group, cfg_name, seed, baseline in SPECS:
        group_dir = base / group
        run_dir = group_dir / cfg_name / "incomplete" / f"seed_{seed}"
        config_path, config = _run_config(group_dir, seed, baseline)
        run_id = config_path.parent.parent.name.rsplit("-", 1)[-1]
        files[config_path.relative_to(repo).as_posix()] = _sha256(config_path)
        configs[method] = {
            "run_id": run_id, "config_path": config_path.relative_to(repo).as_posix(),
            "dataset": config["dataset"], "split_name": config["split_name"],
            "seed": config["seed"], "baseline_name": config.get("baseline_name"),
            **({key: config.get(key) for key in [
                "iOT.problem.gamma", "iOT.problem.lamb", "iOT.problem.epsilon",
                "input_choice.rna.entry", "input_choice.atac.entry",
            ]} if baseline is None else {}),
        }
        if method == "CHAMPOLLION":
            path = run_dir / "test_plan.npy"
            plan = np.load(path, allow_pickle=False)
            _require(plan.shape == (len(ids["rna"]), len(ids["atac"])),
                     "Plan dimensions do not match held-out cells.")
            _require(np.isfinite(plan).all() and (plan >= 0).all(), "Invalid transport plan.")
            _require((plan.sum(axis=0) > 0).all(), "A plan column has no transport mass.")
            # Preserve the original operations and float32 dtype exactly.
            normalized_plan = plan / plan.sum(axis=0)[None, :]
            projected_atac = normalized_plan.T @ rna_pca
            embeddings[method] = np.concatenate((rna_pca, projected_atac), axis=0)
            files[path.relative_to(repo).as_posix()] = _sha256(path)
        else:
            arrays = []
            for mod, filename in [("rna", "latents_mod1.csv"), ("atac", "latents_mod2.csv")]:
                path = run_dir / filename
                # Match the old notebook's pandas CSV parsing and float64 dtype.
                frame = pd.read_csv(path, index_col=0)
                names = frame.index.astype(str)
                if method == "Seurat":
                    names = names.str.removesuffix(f"|{mod.upper()}")
                _require(names.is_unique and np.array_equal(names.to_numpy(), ids[mod]),
                         f"{method} {mod} cells differ from the original held-out order.")
                values = frame.to_numpy()
                _require(np.isfinite(values).all(), f"Nonfinite {method} {mod} latents.")
                arrays.append(values)
                files[path.relative_to(repo).as_posix()] = _sha256(path)
            _require(arrays[0].shape[1] == arrays[1].shape[1],
                     f"{method} latent dimensions differ between modalities.")
            embeddings[method] = np.concatenate(arrays, axis=0)
        values = embeddings[method]
        _require(np.isfinite(values).all(), f"Nonfinite {method} plotting input.")
        records.append({
            "method": method, "group": f"pbmc_all_{group}", "run_id": run_id,
            "seed": seed, "path": run_dir.relative_to(repo).as_posix(),
            "n_features": values.shape[1], "dtype": str(values.dtype),
        })

    provenance = {
        "dataset_path": data_path.relative_to(repo).as_posix(),
        "dataset_file_size_bytes": data_path.stat().st_size,
        "dataset_note": "Only cell IDs, paired_mask, celltype, and RNA X_pca were read; the full H5MU was not hashed.",
        "n_test_cells": {mod: len(names) for mod, names in ids.items()},
        "test_cell_type_counts": counts,
        "file_sha256": files,
        "runs": configs,
        "cell_order": "Held-out RNA in dataset order, followed by held-out ATAC in dataset order.",
        "seurat_ids": "Only the terminal |RNA or |ATAC suffix was stripped for ID validation; rows were not reordered.",
        "projection": "plan / plan.sum(axis=0)[None, :], transposed and multiplied by held-out RNA PCA.",
        "legacy_midas_note": "The preserved qualitative panel uses final_bench_baselines_v0, not the newer quantitative MIDAS experiment.",
    }
    return {
        "plan": plan, "rna_labels": labels["rna"], "atac_labels": labels["atac"],
        "rna_ids": ids["rna"], "atac_ids": ids["atac"], "embeddings": embeddings,
        "sources": pd.DataFrame(records), "provenance": provenance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--experiments-root", type=Path,
                        help="PBMC group directory, relative to --repo (default exp_results/pbmc_all)")
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for the NPZ files and source manifest")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    from quali_helpers import make_adata, compute_umap
    inputs = load_inputs(args.repo, args.experiments_root)
    saved = {
        "modality": np.repeat(["RNA", "ATAC"], [len(inputs["rna_ids"]), len(inputs["atac_ids"])]),
        "celltype": np.concatenate([inputs["rna_labels"], inputs["atac_labels"]]).astype(str),
        "cell_id": np.concatenate([inputs["rna_ids"], inputs["atac_ids"]]).astype(str),
        "method_names": np.asarray(list(inputs["embeddings"]), dtype=str),
    }
    for method, values in inputs["embeddings"].items():
        print(f"Computing {method} UMAP...", flush=True)
        adata = compute_umap(make_adata(values, inputs))
        saved[f"umap_{method}"] = adata.obsm["X_umap"]
    out.mkdir(parents=True, exist_ok=False)
    plan_arrays = {key: inputs[key] if key == "plan" else inputs[key].astype(str)
                   for key in ["plan", "rna_labels", "atac_labels", "rna_ids", "atac_ids"]}
    np.savez_compressed(out / "pbmc_plan.npz", **plan_arrays)
    np.savez_compressed(out / "pbmc_umaps.npz", **saved)
    metadata = {
        "format_version": 1,
        "umap_parameters": {"n_neighbors": 15, "min_dist": .2, "random_state": 0},
        "software_versions": {name: version(name) for name in [
            "scanpy", "anndata", "numpy", "pandas", "scipy", "matplotlib", "seaborn",
            "umap-learn", "pynndescent", "numba", "scikit-learn"]},
        "sources": inputs["provenance"],
        "file_sha256": {name: _sha256(out / name) for name in ["pbmc_plan.npz", "pbmc_umaps.npz"]},
    }
    (out / "qualitative_sources.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved plotting arrays to {out}")


if __name__ == "__main__":
    main()
