"""Diagonal scConfluence baseline trained exclusively on unpaired cells.

The paired bridge is discarded before scConfluence normalization, feature
selection, cost construction, or model fitting. Each remaining assay is treated
as unpaired, even when observation names overlap across modalities. Only these
cells receive embeddings, in the benchmark's original evaluation order.

Common-feature preprocessing and model defaults follow the RNA+ATAC and
RNA+protein tutorials at https://scconfluence.readthedocs.io/en/latest/.
"""

import os
import shutil

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import scanpy as sc
import torch
from anndata import AnnData
from mudata import MuData
from scipy import sparse
from scconfluence import model, unimodal
from scconfluence.dataset_utils import inference_dl_trainer

from benchmark.preprocessing import (
    get_rna_gene_act,
    get_rna_proteins,
    normalize_data,
    normalize_rna,
    process_prior_data,
)


def _correlation_cost(x, y):
    """Pearson distance; an undefined constant-row correlation has distance 1."""
    def unit_rows(values):
        values = values.toarray() if sparse.issparse(values) else np.asarray(values)
        values = np.array(values, dtype=np.float64, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("scConfluence common features must be finite")
        nonconstant = (values != values[:, :1]).any(axis=1)
        values[nonconstant] = process_prior_data(values[nonconstant])
        values[~nonconstant] = 0
        return values

    if x.shape[1] != y.shape[1] or x.shape[1] < 2:
        raise ValueError("scConfluence requires at least two connected common features")
    correlation = unit_rows(x) @ unit_rows(y).T
    return (1.0 - np.clip(correlation, -1.0, 1.0)).astype(np.float32)


def _tfidf(adata):
    """Muon log-TF * log-IDF, avoiding its older NumPy 2 sparse-copy issue."""
    counts = sparse.csr_matrix(adata.X, dtype=np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    feature_totals = np.asarray(counts.sum(axis=0)).ravel()
    inv_totals = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    tf = counts.multiply(inv_totals[:, None]).tocsr()
    tf.data = np.log1p(tf.data * 1e4)
    idf = np.log1p(np.divide(
        adata.n_obs, feature_totals, out=np.zeros_like(feature_totals),
        where=feature_totals > 0,
    ))
    adata.X = tf.multiply(idf).tocsr()


def _pca(adata):
    n_comps = min(100, adata.n_obs - 1, adata.n_vars - 1)
    if n_comps < 1:
        raise ValueError("scConfluence PCA needs at least two unpaired cells and features")
    # Use the explicitly selected feature panel, never a pre-existing HVG mask.
    sc.tl.pca(adata, n_comps=n_comps, zero_center=None, mask_var=None)
    adata.obsm["X_pca"] = np.ascontiguousarray(adata.obsm["X_pca"], dtype=np.float32)


class ScConfluenceRunner:
    """Remove bridge rows, fit diagonal integration, export unpaired embeddings."""

    def __init__(self, save_dir, x_pair_mask, y_pair_mask, seed,
                 wandb_run=None, rm_data=True, gene_prot_names=None,
                 test_mode=False, params=None):
        self.save_dir = save_dir
        # True marks bridge cells to EXCLUDE, not supervised training examples.
        self.x_pair_mask = np.asarray(x_pair_mask)
        self.y_pair_mask = np.asarray(y_pair_mask)
        self.seed = seed
        self.wandb_run = wandb_run
        self.rm_data = rm_data
        self.gene_prot_names = gene_prot_names
        self.test_mode = test_mode
        self.params = {
            "mass": 0.5, "reach": 0.3, "blur": 0.01,
            "iot_loss_weight": 0.01, "sinkhorn_loss_weight": 0.1,
            "n_latent": 16, "max_epochs": 1000, "batch_size": 512,
            "lr": 0.003, "ratio_val": 0.2, "early_stopping": True,
            "patience": 40,
        }
        if params is not None:
            unknown = set(params) - self.params.keys()
            if unknown:
                raise ValueError(f"Unknown scConfluence parameters: {sorted(unknown)}")
            self.params.update(params)
        if not 0 < self.params["mass"] <= 1:
            raise ValueError("scConfluence mass must be in (0, 1]")
        if not isinstance(self.params["n_latent"], int) or self.params["n_latent"] < 1:
            raise ValueError("scConfluence n_latent must be a positive integer")
        self.mass = self.params["mass"]
        self.n_latent = None
        self.modalities = None
        self.mod_test_obs_names = {}
        self.mdata = None

    def _unpaired_data(self, mdata):
        """Build clean inputs from retained raw rows, without inherited transforms."""
        if set(mdata.mod) not in ({"rna", "atac"}, {"rna", "adt"}):
            raise ValueError("scConfluence expects RNA with ATAC or ADT")
        second = next(mod for mod in mdata.mod if mod != "rna")
        self.modalities = ["rna", second]
        data = {}
        for mod, mask in zip(self.modalities, [self.x_pair_mask, self.y_pair_mask]):
            source = mdata[mod]
            if mask.dtype != np.bool_ or mask.shape != (source.n_obs,):
                raise ValueError(f"{mod} paired mask must be a boolean vector of length {source.n_obs}")
            if not source.obs_names.is_unique or not source.var_names.is_unique:
                raise ValueError(f"Cell and feature identifiers must be unique within {mod}")
            if (~mask).sum() < 2:
                raise ValueError(f"scConfluence needs at least two unpaired cells in {mod}; bridge cells are excluded")
            counts = source.layers["counts"] if "counts" in source.layers else source.X
            counts = counts[~mask].astype(np.float32, copy=True)
            values = counts.data if sparse.issparse(counts) else counts
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"scConfluence requires finite nonnegative raw counts in {mod}")
            if (np.asarray(counts.sum(axis=1)).ravel() <= 0).any():
                raise ValueError(f"{mod} contains unpaired cells with no counts")
            # In particular, do not reuse full-data PCA, HVG flags or prior costs.
            adata = AnnData(
                X=counts, obs=source.obs.iloc[np.flatnonzero(~mask)].copy(),
                var=pd.DataFrame(index=source.var_names.copy()),
            )
            self.mod_test_obs_names[mod] = adata.obs_names.copy()
            if mod == "atac":
                names_key = next((key for key in (
                    "gene_activities_var_names", "gene_activities_names"
                ) if key in source.uns), None)
                if "gene_activities" not in source.obsm or names_key is None:
                    raise ValueError("ATAC needs gene_activities and their gene names")
                adata.obsm["gene_activities"] = source.obsm["gene_activities"][~mask].copy()
                adata.uns["gene_activities_var_names"] = list(source.uns[names_key])
            adata.layers["counts"] = adata.X.copy()
            data[mod] = adata

        unpaired = MuData(data)
        if "batch" in mdata.obs:
            unpaired.obs["batch"] = mdata.obs["batch"].reindex(unpaired.obs_names)
        print("scConfluence diagonal baseline: paired bridge discarded before "
              "preprocessing and training; unpaired cells: " + ", ".join(
                  f"{mod}={unpaired[mod].n_obs}" for mod in self.modalities))
        return unpaired

    def preprocess_write(self, mdata):
        """Discard the bridge, then fit every preprocessing step on unpaired cells."""
        pl.seed_everything(seed=self.seed)
        unpaired = self._unpaired_data(mdata)
        second = self.modalities[1]
        if second == "atac":
            prior_x, prior_y, _ = get_rna_gene_act(unpaired, n_pcs=None)
        else:
            prior_x, prior_y = get_rna_proteins(unpaired, self.gene_prot_names)

        # The shared helpers extract aligned features; apply the tutorial's cost
        # preprocessing to copies, before selecting features for the autoencoders.
        cm_rna = AnnData(X=prior_x.copy())
        cm_other = AnnData(X=prior_y.astype(np.float32, copy=True))
        normalize_rna(cm_rna, target_sum=1e4)
        if second == "atac":
            if cm_rna.n_vars > 3000:
                hvg = sc.pp.highly_variable_genes(
                    cm_rna, n_top_genes=3000, flavor="seurat", inplace=False,
                )["highly_variable"].to_numpy()
                cm_rna = cm_rna[:, hvg].copy()
                cm_other = cm_other[:, hvg].copy()
        else:
            normalize_data(cm_other, mod="adt")
        sc.pp.scale(cm_rna)
        sc.pp.scale(cm_other)
        cross_key = f"cross_rna+{second}"
        # All retained cells have biological costs; no bridge mask or fill cost.
        unpaired.uns[cross_key] = _correlation_cost(cm_rna.X, cm_other.X)
        unpaired.uns["cross_keys"] = [cross_key]

        for mod in self.modalities:
            adata = unpaired[mod]
            # Keep mapped genes available for the cost, then remove features
            # observed only in the discarded bridge from the AE targets.
            sc.pp.filter_genes(adata, min_cells=1)
            if adata.n_vars < 2:
                raise ValueError(f"scConfluence needs at least two observed features in {mod}")
            if mod == "rna":
                normalize_rna(adata, target_sum=1e4)
                if adata.n_vars > 3000:
                    raw_hvg = sc.pp.highly_variable_genes(
                        adata, layer="counts", n_top_genes=3000,
                        inplace=False, flavor="seurat_v3",
                    )["highly_variable"].to_numpy()
                    norm_hvg = sc.pp.highly_variable_genes(
                        adata, n_top_genes=3000, flavor="seurat", inplace=False,
                    )["highly_variable"].to_numpy()
                    adata = adata[:, raw_hvg | norm_hvg].copy()
                    unpaired.mod[mod] = adata
                _pca(adata)
            elif mod == "atac":
                _tfidf(adata)
                _pca(adata)
            else:
                normalize_data(adata, mod="adt")
                adata.X = adata.X.astype(np.float32)
        unpaired.update()
        dims = [min(unpaired[mod].n_vars, unpaired[mod].obsm["X_pca"].shape[1])
                if mod != "adt" else unpaired[mod].n_vars for mod in self.modalities]
        self.n_latent = min(self.params["n_latent"], *dims)
        self.mdata = unpaired

    def run(self):
        use_cuda = torch.cuda.is_available()
        aes = {}
        for mod in self.modalities:
            aes[mod] = unimodal.AutoEncoder(
                adata=self.mdata[mod], modality=mod,
                rep_in=None if mod == "adt" else "X_pca",
                rep_out="counts" if mod == "rna" else None,
                batch_key="batch", n_hidden=32 if mod == "adt" else 64,
                n_latent=self.n_latent, type_loss="zinb" if mod == "rna" else "l2",
                reconstruction_weight=5.0 if mod == "atac" else 1.0,
            )
        sc_model = model.ScConfluence(
            mdata=self.mdata, unimodal_aes=aes,
            **{key: self.params[key] for key in (
                "mass", "reach", "blur", "iot_loss_weight", "sinkhorn_loss_weight"
            )},
        )
        sc_model.fit(
            save_path=self.save_dir, use_cuda=use_cuda, test_mode=self.test_mode,
            **{key: self.params[key] for key in (
                "max_epochs", "batch_size", "lr", "ratio_val", "early_stopping", "patience"
            )},
        )
        # Predict each assay separately: shared barcodes must not conflate assays.
        # Trainer.predict handles device placement after fit tears the model down.
        for j, mod in enumerate(self.modalities):
            ae = sc_model.aes[mod]
            loader, trainer = inference_dl_trainer(
                ae.dataset, use_cuda=use_cuda, batch_size=self.params["batch_size"],
            )
            results = trainer.predict(model=ae, dataloaders=loader)
            embeddings = pd.DataFrame(
                np.concatenate([batch["latents"] for batch in results]),
                index=np.concatenate([batch["cell_idxes"] for batch in results]),
            )
            expected = self.mod_test_obs_names[mod]
            if (not embeddings.index.is_unique or len(embeddings) != len(expected)
                    or not expected.isin(embeddings.index).all()):
                raise ValueError(f"scConfluence returned unexpected cell identifiers for {mod}")
            embeddings.loc[expected].to_csv(
                os.path.join(self.save_dir, f"latents_mod{j + 1}.csv")
            )

        if self.rm_data:
            shutil.rmtree(os.path.join(self.save_dir, "lightning_logs"), ignore_errors=True)
            for filename in os.listdir(self.save_dir):
                if filename.startswith("profiler") or filename.endswith("-profiler.txt"):
                    os.remove(os.path.join(self.save_dir, filename))
