import os
import natsort
import shutil

import pandas as pd
import numpy as np
import scanpy as sc
from scipy.sparse import issparse
from scmidas.config import load_config
from scmidas.model import MIDAS
import lightning as L

from scipy import sparse
from scipy.io import mmwrite
import toml

class MidasRunner:
    def __init__(self, save_dir, x_pair_mask, y_pair_mask, seed, wandb_run,
                 rm_data=True):
        self.save_dir = save_dir
        self.wandb_logger = L.pytorch.loggers.WandbLogger(experiment=wandb_run,
                                                          name='default')
        self.seed = seed
        self.rm_data = rm_data
        # the following masks (same for both modalities) indicate which cells are treated as paired cells, for others the pairing information is hidden to the model
        self.x_pair_mask = x_pair_mask  # can be found in mdata.obs["paired_mask"]
        self.y_pair_mask = y_pair_mask  # can be found in mdata.obs["paired_mask"]
        self.data_dir = os.path.join(self.save_dir, "data")
        self.batch_list = []
        self.modalities = None
        self.mod_test_obs_names = {}
        self.model = None
        self.dim_c = None

    def preprocess_write(self, mdata):
        # Set the seed
        L.seed_everything(seed=self.seed)

        modalities = list(mdata.mod.keys())
        if modalities[1] == "rna":
            modalities = modalities[::-1]
        self.modalities = modalities
        self.mod_test_obs_names[modalities[0]] = mdata[modalities[0]][
            ~self.x_pair_mask].obs_names
        self.mod_test_obs_names[modalities[1]] = mdata[modalities[1]][
            ~self.y_pair_mask].obs_names
        for mod in modalities:
            if "counts" in mdata[mod].layers.keys():
                # data might already be processed, restart from raw counts
                mdata.mod[mod].X = mdata[mod].layers["counts"].copy()
            else:
                mdata[mod].layers["counts"] = mdata[mod].X.copy()
            if mod == "rna":
                sc.pp.normalize_total(mdata[mod], inplace=True, target_sum=1e4)
                sc.pp.log1p(mdata[mod])
                # keep 4000 hvg genes like in the single cell best practices example
                sc.pp.highly_variable_genes(mdata[mod], n_top_genes=4000,
                                            flavor="seurat_v3",
                                            batch_key="batch",
                                            subset=True)
            elif mod == "atac":

                # Note: split the atac data by chromosome name, keep common chromosomes.
                chrom = [i for i in mdata['atac'].var_names
                         if i.startswith('ch') and 'X' not in i and 'Y' not in i]
                mdata.mod[mod] = mdata[mod][:, chrom].copy()

                # Keep peaks who are nonzero in at least 4% of cells in one batch
                batch_masks = [(mdata[mod][mdata[mod].obs["batch"] == batch].X > 0)
                               .mean(axis=0) > 0.04
                               for batch in mdata[mod].obs["batch"].unique()]
                keep_peaks = np.array(batch_masks).any(axis=0)
                mdata.mod[mod] = mdata[mod][:, keep_peaks].copy()
                print(f"Keeping {keep_peaks.sum()} peaks in {mod} after filtering")
            mdata[mod].X = mdata[mod].layers["counts"]
            del mdata[mod].layers["counts"]

            if issparse(mdata[mod].X):
                mdata[mod].X = mdata[mod].X.toarray()

            if mod == "atac":
                # Note: Calculate the dimension of each chromosome.
                chrom = [i for i in mdata['atac'].var_names
                         if i.startswith('ch') and 'X' not in i and 'Y' not in i]
                chrom_split_char = ":" if ":" in chrom[0] else "-"
                _, atac_dims = np.unique([i.split(chrom_split_char)[0] for i in chrom],
                                         return_counts=True)

        # # # Settings for the model, such as the layer dimensions.
        configs = load_config()
        # # Note: previous config for scmidas version < 0.1.10
        # # configs['dims_before_enc_atac'] = [512, 128]
        # # configs['dims_after_dec_atac'] = [128, 512]

        self.dim_c = configs["dim_c"]
        # # Note: Use num_workers can speed up training
        configs["num_workers"] = 16 # locally it only works with 0
        configs["persistent_workers"] = False

        # # organize mdata into mtx in dir
        os.mkdir(self.data_dir)
        data_config = []
        # #   create mtx files for joint batches
        joint_batches = mdata[modalities[0]][self.x_pair_mask].obs["batch"].unique()
        for batch in joint_batches:
            batch_save_name = f"joint_{batch}"
            self.batch_list.append(batch_save_name)
            #     # Note: make an extra 'mat' directory to accomodate new version of midas input format.
            os.makedirs(os.path.join(self.data_dir, batch_save_name, 'mat'))
            os.makedirs(os.path.join(self.data_dir, batch_save_name, 'mask'))
            # data_config.append({})
            for k, mod in enumerate(modalities):
                # Note: we change the following codes as it produce 33460 samples for atac, is it an error?
                # batch_mask = ((mdata[mod].obs["batch"] == batch) &
                #     self.x_pair_mask if k == 0 else self.y_pair_mask)
                batch_mask = (mdata[mod].obs["batch"] == batch) & \
                             (self.x_pair_mask if k == 0 else self.y_pair_mask)
                # Note: write the mtx files
                mod_data = pd.DataFrame(mdata[mod][batch_mask].X,
                                        index=mdata[mod][batch_mask].obs_names,
                                        columns=mdata[mod].var_names)
                # Note: use sparse matrix to allow quick saving and training.
                mtx_path = os.path.join(self.data_dir,
                                        batch_save_name,
                                        'mat',
                                        f"{mod}.mtx")
                mmwrite(mtx_path, sparse.csr_matrix(mod_data))
                # Note: save cell names
                pd.DataFrame(mdata[mod][batch_mask].obs_names).to_csv(
                    os.path.join(self.data_dir,
                                 batch_save_name,
                                 "cell_names.csv")
                )
                # data_config[-1][mod] = mtx_path
        # #   Note: create mtx files for unpaired batches
        unpaired_batches = mdata[modalities[0]][~self.x_pair_mask].obs["batch"].unique()
        for batch in unpaired_batches:
            for mod in modalities:
                batch_save_name = f"unpaired_{batch}_{mod}"
                self.batch_list.append(batch_save_name)
                # Note: make an extra 'mat' directory to accomodate new version of scmidas input format.
                os.makedirs(os.path.join(self.data_dir, batch_save_name, 'mat'),
                            exist_ok=True)
                # Note: create a blank directory since there is no mask in this task
                os.makedirs(os.path.join(self.data_dir, batch_save_name, 'mask'),
                            exist_ok=True)
                batch_mask = (mdata[mod].obs["batch"] == batch) & \
                             (~self.x_pair_mask if mod == modalities[0]
                              else ~self.y_pair_mask)
                # write the mtx files
                mod_data = pd.DataFrame(mdata[mod][batch_mask].X,
                                        index=mdata[mod][batch_mask].obs_names,
                                        columns=mdata[mod].var_names)
                # Note: use sparse matrix to allow quick saving and training.
                mtx_path = os.path.join(self.data_dir,
                                        batch_save_name,
                                        'mat',
                                        f"{mod}.mtx")
                mmwrite(mtx_path, sparse.csr_matrix(mod_data))

                # Note: save cell names
                pd.DataFrame(mdata[mod][batch_mask].obs_names).to_csv(
                    os.path.join(self.data_dir,
                                 batch_save_name,
                                 "cell_names.csv")
                )

                data_config.append({mod: mtx_path})

        # Specify data dimensions
        dims_x = {mod: [mdata[mod].shape[1]] for mod in modalities}
        # Note: replace old atac dims to new one
        if 'atac' in modalities:
            dims_x['atac'] = atac_dims.tolist()
        # Note: use toml file to indicate dimension
        os.makedirs(os.path.join(self.data_dir, 'feat'), exist_ok=True)
        with open(os.path.join(self.data_dir, 'feat', 'feat_dims.toml'), 'w') as f:
            toml.dump(dims_x, f)
        transform = {'atac': 'binarize'} if "atac" in modalities else {}

        # Configure MIDAS with the data
        # Note: new api
        self.model = MIDAS.configure_data_from_dir(
            configs,
            self.data_dir,
            transform=transform,
        )

    def run(self):
        trainer = L.Trainer(max_epochs=500, default_root_dir=self.save_dir,
                            logger=self.wandb_logger)
        trainer.fit(model=self.model)
        print("Training finished, now predicting embeddings")
        # Note : new api, pred['z'][mod] is modality embeddings for all available batches.
        pred = self.model.predict(return_pred=True,
                                  joint_latent=False,
                                  mod_latent=True,
                                  impute=False,
                                  batch_correct=False,
                                  translate=False,
                                  input=True)
        for j, mod in enumerate(self.modalities):
            mod_obs_names = np.concatenate([
                pd.read_csv(
                    os.path.join(self.data_dir, batch_name, 'cell_names.csv'),
                    index_col=0).values
                for batch_name in natsort.natsorted(os.listdir(self.data_dir))
                if "joint" in batch_name or mod in batch_name
            ], axis=0).reshape(-1)
            pd.DataFrame(pred['z'][mod],
                         index=mod_obs_names).loc[self.mod_test_obs_names[mod]].iloc[:, :self.dim_c].to_csv(
                os.path.join(self.save_dir, f"latents_mod{j + 1}.csv")
            )
        if self.rm_data:
            shutil.rmtree(self.data_dir)
