"""Prepare scMoMaT's MOp batches 1/4/5 for the RNA–ATAC benchmark.

Run from the repository root:
    python local_analysis/reproducibility/Benchmark/create_MOp_dataset.py --download

The optional download retrieves only the ten required files from the pinned
scMoMaT release in MOp_source_manifest.json. Existing files are verified against
their recorded Git blob hashes. Use --data-dir for an existing local copy and
--output to choose the H5MU destination. The output is not overwritten by default.
Batch 1 supplies the paired bridge; batches 4 and 5 remain naturally unpaired.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from urllib.request import urlopen
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import harmonypy as hm
import mudata as mu
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmark.preprocessing import (
    get_rna_gene_act, normalize_rna, process_prior_data, umodal_process,
)

DATA_DIR = ROOT / "data/MOp/scmomat_files"
OUT_PATH = ROOT / "data/MOp/batch_145_hvg.h5mu"
BATCHES = (1, 4, 5)
MODALITY_BATCHES = {"rna": (1, 4), "atac": (1, 5)}
SEED = 0
SOURCE_MANIFEST = Path(__file__).with_name("MOp_source_manifest.json")


def load_mop(data_dir=DATA_DIR):
    """Keep every released cell/feature and preserve the original metadata."""
    names = {mod: pd.Index((data_dir / filename).read_text().splitlines())
             for mod, filename in [("rna", "genes.txt"), ("atac", "regions.txt")]}
    parts = {"rna": [], "atac": []}
    metadata = []
    for batch in BATCHES:
        obs = pd.read_csv(data_dir / f"meta_c{batch}.csv", index_col=0)
        obs.index = pd.Index([f"b{batch}_{cell}" for cell in obs.index])
        obs["batch"] = str(batch)
        obs["celltype"] = obs["cluster (remapped)"]
        metadata.append(obs)
        for mod, prefix in [("rna", "G"), ("atac", "R")]:
            path = data_dir / f"{prefix}xC{batch}.npz"
            if batch in MODALITY_BATCHES[mod]:
                counts = sp.load_npz(path).T.tocsr().astype(np.float32)
                parts[mod].append(ad.AnnData(
                    X=counts, obs=obs.copy(), var=pd.DataFrame(index=names[mod])))

    modalities = {mod: ad.concat(batches, join="outer")
                  for mod, batches in parts.items()}
    # The source already groups chromosomes lexicographically, as MIDAS expects.
    atac = modalities["atac"]
    atac.var["source_region"] = atac.var_names.to_numpy()
    atac.var_names = [f"{chrom}:{start}-{end}" for chrom, start, end in
                      (name.rsplit("_", 2) for name in atac.var_names)]
    for adata in modalities.values():
        for key in ("batch", "celltype"):
            adata.obs[key] = adata.obs[key].astype("category")
    with mu.set_options(pull_on_update=False):
        mdata = mu.MuData(modalities)
    mdata.obs = pd.concat(metadata).loc[mdata.obs_names].copy()
    for key in ("batch", "celltype"):
        mdata.obs[key] = mdata.obs[key].astype("category")
    paired = mdata["rna"].obs_names.intersection(mdata["atac"].obs_names)
    mdata.obs["paired_mask"] = mdata.obs_names.isin(paired)
    mdata.uns["dataset_name"] = "MOp"
    return mdata


def preprocess_mop(mdata, gene_region, seed=SEED):
    """Use the shared Champollion helpers without intersecting/filtering cells."""
    np.random.seed(seed)
    rna, atac = mdata["rna"], mdata["atac"]
    genes = rna.var_names.to_numpy()
    # Retain the full prior and raw activities, including the paired ATAC cells.
    rna.varm["gene_region"] = gene_region
    rna.uns["gene_region_var_names"] = atac.var_names.to_numpy()
    raw_activities = (atac.X @ gene_region.T).tocsr().astype(np.float32)
    activities = ad.AnnData(X=raw_activities.copy())
    normalize_rna(activities, target_sum=1e4)
    atac.obsm["gene_activities_normalized"] = activities.X

    for mod in ("rna", "atac"):
        print(f"Processing {mod}: {mdata[mod].shape}", flush=True)
        # Saves counts, normalizes/logs X, scores features, scales, and runs PCA50.
        umodal_process(mdata[mod], mod)
        harmony = hm.run_harmony(mdata[mod].obsm["X_pca"], mdata[mod].obs,
                                 ["batch"], random_state=seed)
        mdata[mod].obsm["X_harmony"] = harmony.Z_corr.T.astype(np.float32)

    # The shared prior helper expects normalized activities under this key.
    # Only genes with a peak link inform the prior; all genes remain in the data.
    linked = np.asarray(gene_region.getnnz(axis=1)).ravel() > 0
    atac.obsm["gene_activities"] = activities.X[:, linked]
    atac.uns["gene_activities_var_names"] = genes[linked]
    prior_x, prior_y, _ = get_rna_gene_act(mdata, n_pcs=100)
    for adata, prior in [(rna, prior_x), (atac, prior_y)]:
        adata.obsm["prior_data"] = process_prior_data(prior).astype(np.float32)
        for key in ("X_pca", "X_harmony", "prior_data"):
            if not np.isfinite(adata.obsm[key]).all():
                raise ValueError(f"Non-finite values in {key}")
    # Baselines receive unnormalized sums and can apply their own processing.
    atac.obsm["gene_activities"] = raw_activities
    atac.uns["gene_activities_var_names"] = genes
    mdata.uns["prior_genes"] = genes[linked]
    mdata.uns["preprocessing"] = {
        "seed": seed, "batches": list(BATCHES), "prior_n_pcs": 100,
        "gene_activity_target_sum": 1e4, "harmony_batch_key": "batch",
        "versions": {name: version(name) for name in
                     ("numpy", "scipy", "scanpy", "anndata", "mudata",
                      "scikit-learn", "harmonypy")},
    }
    return mdata


def verify_source_file(path, record):
    """Check the size and Git blob hash recorded for the released file."""
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected source-file size: {path}")
    digest = hashlib.sha1(f"blob {record['bytes']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["git_blob_sha1"]:
        raise ValueError(f"Source-file checksum differs from the pinned release: {path}")


def prepare_source_files(data_dir, manifest, download=False):
    """Fetch missing release files when requested, then verify every input."""
    if download:
        data_dir.mkdir(parents=True, exist_ok=True)
    for record in manifest["files"]:
        path = data_dir / record["path"]
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Missing {path}; use --download or supply --data-dir")
            print(f"Downloading {record['path']}", flush=True)
            with tempfile.NamedTemporaryFile(dir=data_dir, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with urlopen(record["source_url"], timeout=60) as response:
                        shutil.copyfileobj(response, stream)
                    stream.flush()
                    verify_source_file(temporary, record)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        verify_source_file(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    parser.add_argument("--download", action="store_true", help="Download missing files from the pinned release")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output H5MU")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; choose --output or explicitly use --overwrite: {args.output}")
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    prepare_source_files(args.data_dir, manifest, download=args.download)
    mdata = load_mop(args.data_dir)
    gene_region = sp.load_npz(args.data_dir / "GxR.npz").tocsr()
    mdata = preprocess_mop(mdata, gene_region)
    mdata.uns["source_repository"] = manifest["repository"]
    mdata.uns["source_commit"] = manifest["commit"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mdata.write_h5mu(args.output, compression="gzip")
    print(f"Saved {args.output}: {mdata.n_obs} cells, "
          f"{mdata.obs['paired_mask'].sum()} paired", flush=True)


if __name__ == "__main__":
    main()
