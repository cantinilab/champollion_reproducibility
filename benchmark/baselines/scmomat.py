import os

import numpy as np
import pandas as pd
import scanpy as sc
import scmomat
import torch
from anndata import AnnData
from mudata import MuData


class ScMoMaTRunner:
    """Represent each real batch as bridge and separate unpaired modality blocks."""

    def __init__(self, save_dir, x_pair_mask, y_pair_mask, seed,
                 wandb_run=None, rm_data=True, params=None, gene_prot_names=None):
        self.save_dir = save_dir
        self.x_pair_mask = np.asarray(x_pair_mask, dtype=bool)
        self.y_pair_mask = np.asarray(y_pair_mask, dtype=bool)
        self.seed = seed
        self.wandb_run = wandb_run
        self.rm_data = rm_data
        self.gene_prot_names = gene_prot_names
        # 4000 HVGs is our benchmark convention; the paper varies by dataset.
        self.params = {
            "n_hvg": 4000,
            "n_peaks": 20_000,
            "K": 30,
            "T": 4000,
            "batch_size": 0.1,
            "lr": 1e-2,
            "lamb": 0.001,
            "interval": 1000,
        }
        if params is not None:
            self.params.update(params)
        self.modalities = None
        self.mod_test_obs_names = {}
        self.counts = None
        self.batch_obs_names = []

    @staticmethod
    def _raw_counts(adata):
        return adata.layers["counts"] if "counts" in adata.layers else adata.X

    @staticmethod
    def _activity_genes(atac):
        if ("gene_activities" not in atac.obsm
                or "gene_activities_var_names" not in atac.uns):
            raise ValueError("ATAC needs gene_activities and gene_activities_var_names")
        genes = pd.Index(atac.uns["gene_activities_var_names"])
        if not genes.is_unique:
            raise ValueError("Gene activity gene names must be unique")
        if atac.obsm["gene_activities"].shape != (atac.n_obs, len(genes)):
            raise ValueError("Gene activity dimensions must match cells and gene names")
        return genes

    def _protein_genes(self, rna, adt):
        if self.gene_prot_names is None:
            raise ValueError("RNA/ADT pseudo-counts require gene_prot_names")
        # Preserve measured ADT order, choosing one available gene per protein.
        # Different proteins may still share the same source gene (e.g. CD45).
        protein_genes = {}
        for protein in adt.var_names:
            candidates = self.gene_prot_names.get(protein, [])
            if isinstance(candidates, str):
                candidates = [candidates]
            gene = next((gene for gene in candidates if gene in rna.var_names), None)
            if gene is not None:
                protein_genes[protein] = gene
        return pd.Series(protein_genes, dtype=object)

    def preprocess_write(self, mdata: MuData):
        """Select features and prepare scMoMaT's per-batch count matrices."""
        if set(mdata.mod) not in ({"rna", "atac"}, {"rna", "adt"}):
            raise ValueError("scMoMaT expects RNA paired with ATAC or ADT")
        other_mod = next(mod for mod in mdata.mod if mod != "rna")
        self.modalities = ["rna", other_mod]
        for mod, mask in zip(self.modalities, [self.x_pair_mask, self.y_pair_mask]):
            if mask.shape != (mdata[mod].n_obs,):
                raise ValueError(f"Paired mask must match the number of cells in {mod}")
            if (not mdata[mod].obs_names.is_unique
                    or not mdata[mod].var_names.is_unique):
                raise ValueError(f"Cell and feature identifiers must be unique within {mod}")
            if mdata[mod].obs["batch"].isna().any():
                raise ValueError(f"Missing batch labels in {mod}")
            self.mod_test_obs_names[mod] = mdata[mod].obs_names[~mask].copy()

        paired_names = mdata["rna"].obs_names[self.x_pair_mask]
        other_paired_names = mdata[other_mod].obs_names[self.y_pair_mask]
        if (len(paired_names) != len(other_paired_names)
                or not paired_names.isin(other_paired_names).all()):
            raise ValueError("The paired masks must identify the same bridge cells")
        if len(paired_names) == 0:
            raise ValueError("scMoMaT requires a paired bridge to connect the modalities")

        # Score raw RNA independently of any preprocessing used by our method.
        rna = AnnData(
            X=self._raw_counts(mdata["rna"]).copy(),
            obs=mdata["rna"].obs[["batch"]].copy(),
            var=pd.DataFrame(index=mdata["rna"].var_names.copy()),
        )
        if other_mod == "atac":
            activity_genes = self._activity_genes(mdata["atac"])
            # Spend the HVG budget only on genes represented in both matrices.
            rna = rna[:, rna.var_names.isin(activity_genes)].copy()
            if rna.n_vars == 0:
                raise ValueError("RNA and gene activities have no shared genes")
        else:
            protein_genes = self._protein_genes(rna, mdata["adt"])

        sc.pp.filter_genes(rna, min_cells=1)
        if rna.n_vars == 0:
            raise ValueError("No RNA genes remain after expression filtering")
        hvg = sc.pp.highly_variable_genes(
            rna, n_top_genes=min(self.params["n_hvg"], rna.n_vars),
            flavor="seurat_v3", batch_key="batch", span=0.5, inplace=False,
        )["highly_variable"]
        data = {"rna": rna[:, hvg], other_mod: mdata[other_mod]}
        activity_indices = protein_gene_indices = None
        if other_mod == "atac":
            activity_indices = activity_genes.get_indexer(data["rna"].var_names)
            # baseline_wrap supplies raw X; Seurat expects normalized log counts.
            sc.pp.normalize_total(mdata["atac"], target_sum=1e4)
            sc.pp.log1p(mdata["atac"])
            sc.pp.highly_variable_genes(
                mdata["atac"], flavor="seurat", inplace=True,
                n_top_genes=min(self.params["n_peaks"], mdata["atac"].n_vars),
            )
            data["atac"] = mdata["atac"][:, mdata["atac"].var["highly_variable"]]
            print(f"scMoMaT: retained {data['atac'].n_vars:,} of "
                  f"{mdata['atac'].n_vars:,} ATAC peaks (global Seurat selection).")
        else:
            # Propagate expression/HVG filtering to both real and pseudo ADT.
            protein_genes = protein_genes[protein_genes.isin(data["rna"].var_names)]
            if protein_genes.empty:
                raise ValueError("No mapped proteins remain after RNA gene filtering")
            data["adt"] = mdata["adt"][:, protein_genes.index]
            protein_gene_indices = data["rna"].var_names.get_indexer(protein_genes)
            print(f"scMoMaT: retained {data['adt'].n_vars:,} of "
                  f"{mdata['adt'].n_vars:,} proteins with retained RNA genes.")
        self._build_counts(data, paired_names, activity_indices, protein_gene_indices)

    def _build_counts(self, data, paired_names, activity_indices=None,
                      protein_gene_indices=None):
        """Split by real batch and modality availability, retaining row identities."""
        self.counts = {
            "nbatches": 0,
            "feats_name": {mod: np.array(data[mod].var_names)
                           for mod in self.modalities},
            **{mod: [] for mod in self.modalities},
        }
        self.batch_obs_names = []

        # A bridge block shares cell factors, so both matrices must use the same
        # cell order. Batch-label pairs also support different assay batch names.
        bridge_batches = pd.DataFrame({
            mod: data[mod].obs.loc[paired_names, "batch"]
            for mod in self.modalities
        })
        for _, group in bridge_batches.groupby(self.modalities, sort=False, observed=True):
            self._add_batch(data, {mod: group.index for mod in self.modalities},
                            activity_indices, protein_gene_indices)

        # Keep unpaired views separate even when their cell identifiers overlap.
        for mod in self.modalities:
            unpaired = data[mod].obs.loc[self.mod_test_obs_names[mod], ["batch"]]
            for _, group in unpaired.groupby("batch", sort=False, observed=True):
                self._add_batch(data, {mod: group.index},
                                activity_indices, protein_gene_indices)

    def _add_batch(self, data, cell_names, activity_indices=None,
                   protein_gene_indices=None):
        """Normalize observed matrices, then fill available pseudo-count views."""
        matrices = {}
        for mod in self.modalities:
            matrix = None
            if mod in cell_names:
                matrix = self._raw_counts(data[mod][cell_names[mod]])
                if hasattr(matrix, "toarray"):
                    matrix = matrix.toarray()
                matrix = np.asarray(matrix, dtype=np.float64)
                if mod != "atac" and not np.any(matrix > 0):
                    raise ValueError(
                        f"{mod} block {self.counts['nbatches']} has no positive "
                        "counts after feature selection"
                    )
                # Official PBMC recipe: RNA quantile normalization, ADT log1p
                # then quantile normalization, and ATAC binarization.
                matrix = scmomat.preprocess(
                    matrix,
                    modality="ATAC" if mod == "atac" else "RNA",
                    log=(mod == "adt"),
                ).astype(np.float32)
            matrices[mod] = matrix

        if activity_indices is not None and "rna" not in cell_names:
            activities = data["atac"][cell_names["atac"]].obsm["gene_activities"]
            if isinstance(activities, pd.DataFrame):
                activities = activities.to_numpy()
            activities = activities[:, activity_indices]
            if hasattr(activities, "toarray"):
                activities = activities.toarray()
            # Paper Methods, "Calculating pseudo-count matrices": pseudo-RNA
            # remains binary even though it occupies an RNA modality slot.
            matrices["rna"] = (np.asarray(activities) > 0).astype(np.float32)
        elif protein_gene_indices is not None and "adt" not in cell_names:
            # Authors' test/test_simulated_3modalities.py constructs pseudo-ADT
            # from already-preprocessed RNA, without a second normalization:
            # https://github.com/PeterZZQ/scMoMaT/blob/main/test/test_simulated_3modalities.py
            matrices["adt"] = matrices["rna"][:, protein_gene_indices].copy()

        for mod in self.modalities:
            self.counts[mod].append(matrices[mod])
        # Only observed assays own exported embeddings, including when unpaired
        # views have overlapping barcodes. Pseudo-counts add no cell identities.
        self.batch_obs_names.append(cell_names)
        self.counts["nbatches"] += 1

    def run(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.wandb_run is not None:
            self.wandb_run.config.update({f"scmomat.{key}": value
                                          for key, value in self.params.items()})

        model = scmomat.scmomat_model(
            counts=self.counts,
            K=self.params["K"],
            batch_size=self.params["batch_size"],
            interval=self.params["interval"],
            lr=self.params["lr"],
            lamb=self.params["lamb"],
            seed=self.seed,
            device=device,
        )
        losses = model.train_func(T=self.params["T"])
        if self.wandb_run is not None:
            steps = [step for step in range(1, self.params["T"] + 1)
                     if step == 1 or step % self.params["interval"] == 0]
            for step, loss in zip(steps, losses):
                self.wandb_run.log({"train/loss": float(loss), "step": step})

        cell_factors = model.extract_cell_factors()
        for index, mod in enumerate(self.modalities, start=1):
            embeddings = pd.concat([
                pd.DataFrame(factors, index=names[mod])
                for factors, names in zip(cell_factors, self.batch_obs_names)
                if mod in names
            ])
            # The shared evaluator reads CSV rows positionally, not by cell ID.
            embeddings.loc[self.mod_test_obs_names[mod]].to_csv(
                os.path.join(self.save_dir, f"latents_mod{index}.csv")
            )
        if self.rm_data:
            self.counts = None
