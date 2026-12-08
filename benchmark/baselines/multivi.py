import os

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from mudata import MuData
from scipy import sparse


class MultiVIRunner:
    """MultiVI for semi-paired RNA/ATAC or RNA/ADT count data.

    Only bridge cells share a row across modalities. Held-out cells have
    separate rows, so their pairing is hidden during training. Missing assays
    are zero-filled; observed assays use ``layers["counts"]`` or raw ``X``.

    RNA HVGs and unfiltered ADT counts follow the upstream RNA/protein example:
    https://github.com/scverse/scvi-tools/blob/1.5.1/tests/model/test_multivi.py
    Batch annotations follow the MultiVI tutorial:
    https://docs.scvi-tools.org/en/stable/tutorials/notebooks/multimodal/MultiVI_tutorial.html
    """

    def __init__(self, save_dir, x_pair_mask, y_pair_mask, seed,
                 wandb_run=None, rm_data=True, params=None):
        self.save_dir = save_dir
        self.x_pair_mask = np.asarray(x_pair_mask, dtype=bool)
        self.y_pair_mask = np.asarray(y_pair_mask, dtype=bool)
        self.seed = seed
        self.wandb_run = wandb_run
        self.rm_data = rm_data
        # RNA/ATAC feature selection follows scVI/PeakVI; retain all ADTs.
        # Model/training defaults, except the local two-epoch smoke test.
        # Use max_epochs=500 for full runs; early stopping remains enabled.
        self.params = {
            "n_hvg": 4000,
            "min_atac_detection": 0.05,
            "n_latent": None,
            "n_hidden": None,
            "n_layers_encoder": 2,
            "n_layers_decoder": 2,
            "max_epochs": 500,
            "batch_size": 128,
            "lr": 1e-4,
            "early_stopping": True,
            "modality_weights": "equal",
            "modality_penalty": "Jeffreys",
            "gene_likelihood": "zinb",
        }
        if params is not None:
            self.params.update(params)
        self._custom_atac_detection = (
            params is not None and "min_atac_detection" in params
        )
        self.modalities = None
        self.mod_test_obs_names = {}
        self.test_rows = {}
        self.mdata = None

    def preprocess_write(self, mdata: MuData):
        """Filter raw counts, then assemble aligned sparse modality matrices."""
        if set(mdata.mod) not in ({"rna", "atac"}, {"rna", "adt"}):
            raise ValueError("This MultiVI wrapper expects RNA and ATAC or RNA and ADT")
        other_mod = "atac" if "atac" in mdata.mod else "adt"
        self.modalities = ["rna", other_mod]
        if not self._custom_atac_detection:
            # MOp's sparse ATAC batches need a lower pooled detection threshold.
            self.params["min_atac_detection"] = (
                0.01 if mdata.uns.get("dataset_name") == "MOp" else 0.05
            )
        for mod, mask in zip(self.modalities, [self.x_pair_mask, self.y_pair_mask]):
            if not mdata[mod].obs_names.is_unique:
                raise ValueError(f"Cell identifiers must be unique within {mod}")
            if mdata[mod].obs["batch"].isna().any():
                raise ValueError(f"Missing batch labels in {mod}")
            self.mod_test_obs_names[mod] = mdata[mod].obs_names[~mask].copy()

        paired_names = mdata["rna"].obs_names[self.x_pair_mask]
        other_paired_names = mdata[other_mod].obs_names[self.y_pair_mask]
        if (len(paired_names) != len(other_paired_names)
                or not paired_names.isin(other_paired_names).all()):
            raise ValueError("The paired masks must identify the same bridge cells")
        if len(paired_names) == 0:
            raise ValueError("MultiVI requires a paired bridge to connect the modalities")
        if not np.array_equal(
            mdata["rna"].obs.loc[paired_names, "batch"].astype(str),
            mdata[other_mod].obs.loc[paired_names, "batch"].astype(str),
        ):
            raise ValueError("Bridge cells must have matching sample batch labels")

        data = {}
        for mod in self.modalities:
            source = mdata[mod]
            counts = source.layers["counts"] if "counts" in source.layers else source.X
            adata = AnnData(
                X=sparse.csr_matrix(counts, dtype=np.float32),
                obs=source.obs[["batch"]].copy(),
                var=pd.DataFrame(index=source.var_names.copy()),
            )
            if mod == "rna":
                sc.pp.filter_genes(adata, min_cells=1)
                sc.pp.highly_variable_genes(
                    adata, flavor="seurat_v3", batch_key="batch", subset=True,
                    span=0.5,
                    n_top_genes=min(self.params["n_hvg"], adata.n_vars),
                )
            elif mod == "atac":
                # Count observed ATAC cells before adding missing-modality zeros.
                min_cells = int(np.ceil(self.params["min_atac_detection"] * adata.n_obs))
                sc.pp.filter_genes(adata, min_cells=min_cells)
            # ADTs retain their full count panel, without HVG selection,
            # prevalence filtering, normalization or binarization.
            if np.any(np.asarray(adata.X.sum(axis=1)).ravel() == 0):
                raise ValueError(f"Some observed {mod} cells have no counts after filtering")
            print(f"MultiVI: retained {adata.n_vars:,} of {source.n_vars:,} {mod} features")
            data[mod] = adata
        self._build_mudata(data, paired_names)

    def _build_mudata(self, data, paired_names):
        """Rows are bridge, RNA-only, then other-assay-only, in input order."""
        other_mod = self.modalities[1]
        rna, other = data["rna"], data[other_mod]
        rna_names = self.mod_test_obs_names["rna"]
        other_names = self.mod_test_obs_names[other_mod]
        n_paired, n_rna, n_other = len(paired_names), len(rna_names), len(other_names)

        obs = pd.concat([
            rna.obs.loc[paired_names].assign(modality="paired"),
            rna.obs.loc[rna_names].assign(modality="rna_only"),
            other.obs.loc[other_names].assign(modality=f"{other_mod}_only"),
        ], ignore_index=True)
        obs.index = obs.index.astype(str)
        obs["batch"] = obs["batch"].astype(str)

        # Keep raw counts for both modalities; MultiVI binarizes the ATAC
        # reconstruction target internally. Missing modalities get zero rows.
        matrices = {
            "rna": sparse.vstack([
                rna[paired_names].X, rna[rna_names].X,
                sparse.csr_matrix((n_other, rna.n_vars), dtype=np.float32),
            ], format="csr"),
            other_mod: sparse.vstack([
                other[paired_names].X,
                sparse.csr_matrix((n_rna, other.n_vars), dtype=np.float32),
                other[other_names].X,
            ], format="csr"),
        }
        self.mdata = MuData({
            mod: AnnData(X=matrices[mod], obs=pd.DataFrame(index=obs.index),
                         var=data[mod].var[[]].copy())
            for mod in self.modalities
        })
        self.mdata.obs = obs
        self.test_rows = {
            "rna": slice(n_paired, n_paired + n_rna),
            other_mod: slice(n_paired + n_rna, n_paired + n_rna + n_other),
        }

    def run(self):
        import scvi

        scvi.settings.seed = self.seed
        other_mod = self.modalities[1]
        other_layer = "atac_layer" if other_mod == "atac" else "protein_layer"
        # Tutorial: availability is the main batch; sample batches are covariates.
        # Register ADT as protein, omitting ATAC entirely for RNA/ADT data.
        # MULTIVI infers feature counts, including n_regions=0, from this registry.
        scvi.model.MULTIVI.setup_mudata(
            self.mdata, batch_key="modality", categorical_covariate_keys=["batch"],
            modalities={"rna_layer": "rna", other_layer: other_mod},
        )
        model_kwargs = {
            key: self.params[key]
            for key in ("n_latent", "n_hidden", "n_layers_encoder",
                        "n_layers_decoder", "modality_weights",
                        "modality_penalty", "gene_likelihood")
        }
        model = scvi.model.MULTIVI(self.mdata, **model_kwargs)
        logger = None
        if self.wandb_run is not None:
            from lightning.pytorch.loggers import WandbLogger

            self.wandb_run.config.update({f"multivi.{key}": value
                                          for key, value in self.params.items()})
            logger = WandbLogger(experiment=self.wandb_run)
        model.train(
            max_epochs=self.params["max_epochs"],
            lr=self.params["lr"],
            batch_size=self.params["batch_size"],
            early_stopping=self.params["early_stopping"],
            accelerator="auto", devices=1,
            default_root_dir=str(self.save_dir), logger=logger,
        )

        latents = model.get_latent_representation(modality="joint")
        for index, mod in enumerate(self.modalities, start=1):
            pd.DataFrame(
                latents[self.test_rows[mod]], index=self.mod_test_obs_names[mod],
            ).to_csv(os.path.join(self.save_dir, f"latents_mod{index}.csv"))
        if self.rm_data:
            self.mdata = None
