#!/usr/bin/env python3
"""Assemble the seven prepared OP Cite or OP Multiome benchmark splits.

Run after the embedding jobs submitted by opp_split_embeddings.py have finished:

    python assemble_opp_splits.py --dataset cite_opp
    python assemble_opp_splits.py --dataset multi_opp

Inputs are data/cite_opp_ready.h5mu or data/openproblems_ready.h5mu (with
raw counts in X), plus data/<dataset>_embeddings/tr_frac_<split>/<modality>/
CSV files from opp_split_embeddings.py. The Multiome input must also contain
ATAC obsm['gene_activities'] and uns['gene_activities_var_names'].

The original batch lists, seed-42 shuffle, 500-cell single-batch bridge,
fractional bridges, fixed test cells, normalization and prior construction
are preserved. All seven splits are assembled in the notebook's order; this
also preserves the random-state sequence used by the Multiome prior PCA.
The CITE gene/protein mapping comes from configs/benchmarks/cite_opp/cite_opp.yaml
and matches the original notebook. Input embeddings are loaded from CSVs;
the Multiome prior's joint PCA is computed during assembly.

Outputs are data/<dataset>/split_<split>.h5mu, with gzip compression. Default
paths are relative to this script; explicit paths are relative to the current
directory. Existing outputs require --overwrite. --input, --embeddings-dir
and --output-dir allow different locations without editing the script.
"""

import argparse
import gc
from pathlib import Path
import tempfile

import muon as mu
import numpy as np
import pandas as pd
from scipy.sparse import issparse
import yaml

from benchmark.preprocessing import (
    normalize_data, get_rna_gene_act, get_rna_proteins, process_prior_data,
)


ROOT = Path(__file__).resolve().parent
SPLITS = ("smallest", 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
LATENT_DIMS = (16, 32, 64)
DATASETS = {
    "cite_opp": {
        "input": "cite_opp_ready.h5mu",
        "modalities": ("rna", "adt"),
        "train_batches": ["s3d7", "s3d1", "s2d5", "s2d2", "s1d3", "s4d1", "s4d8"],
    },
    "multi_opp": {
        "input": "openproblems_ready.h5mu",
        "modalities": ("rna", "atac"),
        "train_batches": ["s4d8", "s1d2", "s2d1", "s3d6", "s3d7", "s1d3", "s2d5"],
    },
}


def get_tr_names(mdata, tr_frac, tr_batches, seed=42):
    """Original cell selection, including its NumPy random-state behavior."""
    np.random.seed(seed)
    if tr_frac == "smallest":
        tr_batches = [tr_batches[0]]
    obs_names = list(mdata[mdata.obs["batch"].isin(tr_batches)].obs_names)
    np.random.shuffle(obs_names)
    if tr_frac == "smallest":
        spl_size = 500
    else:
        n = len(obs_names)
        spl_size = int(n * tr_frac)
    return obs_names[:spl_size]


def embedding_files(embeddings_dir, modalities):
    """Resolve every required CSV before loading the large source dataset."""
    files, missing = {}, []
    for split in SPLITS:
        files[split] = {}
        for mod in modalities:
            folder = embeddings_dir / f"tr_frac_{split}" / mod
            # The producer writes PCA.csv; the old notebook used pca.csv.
            pca = folder / "PCA.csv"
            if not pca.is_file():
                pca = folder / "pca.csv"
            entries = {"X_pca": (pca, 50), "X_harmony": (folder / "harmony.csv", 50)}
            if mod != "adt":
                entries.update({f"X_scVI_{dim}": (folder / f"scvi_{dim}.csv", dim)
                                for dim in LATENT_DIMS})
            files[split][mod] = entries
            missing.extend(path for path, _ in entries.values() if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing embedding CSVs; finish opp_split_embeddings.py first:\n"
                                + "\n".join(str(path) for path in missing))
    return files


def load_embedding(path, cell_names, n_components):
    """Preserve the notebook's CSV parsing and align rows by cell identity."""
    frame = pd.read_csv(path, index_col=0)
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate cell identifiers in {path}")
    missing = cell_names.difference(frame.index)
    if len(missing):
        raise ValueError(f"{path} is missing {len(missing)} selected cells; first: {missing[0]}")
    values = frame.loc[cell_names].values
    if values.shape != (len(cell_names), n_components) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {n_components}-component embeddings in {path}")
    return values


def assemble_split(mdata, train_names, test_names, dataset_name, files, gene_prot_names=None):
    """The original assembly and preprocessing operations for one bridge."""
    spec = DATASETS[dataset_name]
    split_mdata = mdata[train_names + test_names].copy()
    split_mdata.obs["paired_mask"] = split_mdata.obs["batch"].isin(spec["train_batches"])
    for mod in spec["modalities"]:
        for entry, (path, n_components) in files[mod].items():
            split_mdata[mod].obsm[entry] = load_embedding(path, split_mdata.obs_names, n_components)
        if not issparse(split_mdata[mod].X):
            split_mdata.mod[mod].X = split_mdata[mod].X.astype("float32")
        split_mdata[mod].layers["counts"] = split_mdata[mod].X.copy()
        normalize_data(split_mdata[mod], mod=mod)
    if dataset_name == "cite_opp":
        prior_x, prior_y = get_rna_proteins(split_mdata, gene_prot_names=gene_prot_names)
    else:
        prior_x, prior_y, _ = get_rna_gene_act(split_mdata, n_pcs=100)
    split_mdata[spec["modalities"][0]].obsm["prior_data"] = process_prior_data(prior_x)
    split_mdata[spec["modalities"][1]].obsm["prior_data"] = process_prior_data(prior_y)
    return split_mdata


def assemble_splits(dataset_name, input_path=None, embeddings_dir=None, output_dir=None, overwrite=False):
    if dataset_name not in DATASETS:
        raise ValueError("Choose cite_opp or multi_opp")
    spec = DATASETS[dataset_name]
    input_path = Path(input_path or ROOT / "data" / spec["input"]).resolve()
    embeddings_dir = Path(embeddings_dir or ROOT / "data" / f"{dataset_name}_embeddings").resolve()
    output_dir = Path(output_dir or ROOT / "data" / dataset_name).resolve()
    outputs = {split: output_dir / f"split_{split}.h5mu" for split in SPLITS}
    if input_path in outputs.values():
        raise ValueError("An output would replace the source dataset")
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Outputs already exist; use --overwrite to replace them:\n"
                              + "\n".join(str(path) for path in existing))
    if not input_path.is_file():
        raise FileNotFoundError(f"Prepared source dataset not found: {input_path}")
    files = embedding_files(embeddings_dir, spec["modalities"])
    gene_prot_names = None
    if dataset_name == "cite_opp":
        config = yaml.safe_load((ROOT / "configs/benchmarks/cite_opp/cite_opp.yaml").read_text())
        gene_prot_names = config["preprocessing"]["gene_prot_names"]

    print(f"Loading {input_path}", flush=True)
    mdata = mu.read(input_path)
    if set(mdata.mod) != set(spec["modalities"]) or not mdata.obs_names.is_unique:
        raise ValueError("Expected the two dataset modalities with unique cell identifiers")
    for mod in spec["modalities"]:
        if not mdata[mod].obs_names.equals(mdata.obs_names):
            raise ValueError(f"Expected fully paired {mod} cells in the original dataset order")
    mdata.obs[["batch", "celltype"]] = mdata["rna"].obs[["batch", "celltype"]].copy()
    if mdata.obs[["batch", "celltype"]].isna().any().any():
        raise ValueError("Missing RNA batch or cell-type annotations")
    if not set(spec["train_batches"]) <= set(mdata.obs["batch"]):
        raise ValueError("The prepared source is missing one or more original training batches")
    test_batches = [b for b in mdata["rna"].obs["batch"].unique() if b not in spec["train_batches"]]
    # Precompute every selection before any prior PCA, exactly as in the notebook.
    train_names = {split: get_tr_names(mdata, split, spec["train_batches"], seed=42) for split in SPLITS}
    test_names = list(mdata[mdata.obs["batch"].isin(test_batches)].obs_names)
    if not test_names or len(train_names["smallest"]) != 500 or any(not names for names in train_names.values()):
        raise ValueError("Expected a nonempty test set and seven bridges, including exactly 500 cells")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for split, output in outputs.items():
        data = assemble_split(mdata, train_names[split], test_names, dataset_name, files[split], gene_prot_names)
        data.uns["op_split_assembly"] = {
            "dataset": dataset_name, "split": str(split), "seed": 42,
            "train_batches": spec["train_batches"], "test_batches": test_batches,
            "n_bridge": len(train_names[split]), "n_test": len(test_names),
            "source_dataset": str(input_path), "embeddings_dir": str(embeddings_dir),
        }
        # A failed write must not replace an existing completed dataset.
        with tempfile.NamedTemporaryFile(prefix=f".{output.stem}-", suffix=".h5mu", dir=output_dir, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            data.write_h5mu(temporary, compression="gzip")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        summary.append({"split": str(split), "n_bridge": len(train_names[split]), "n_test": len(test_names)})
        print(f"Saved {output}: {len(train_names[split])} bridge + {len(test_names)} test cells", flush=True)
        del data
        gc.collect()
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--input", dest="input_path", type=Path)
    parser.add_argument("--embeddings-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    assemble_splits(args.dataset, args.input_path, args.embeddings_dir, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
