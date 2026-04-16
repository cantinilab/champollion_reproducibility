import os
import scanpy as sc
from anndata import AnnData
from mudata import MuData
import subprocess


class SeuratRunner:
    def __init__(self, save_dir, x_pair_mask, y_pair_mask, seed, rm_data=True):
        self.save_dir = save_dir
        self.rm_data = rm_data
        self.x_pair_mask = x_pair_mask
        self.y_pair_mask = y_pair_mask
        self.seed = seed

    def preprocess_write(self, mdata):
        if "adt" in mdata.mod.keys():
            self.mod2 = "adt"
        else:
            self.mod2 = "atac"
        for mod in mdata.mod.keys():
            if "counts" in mdata[mod].layers.keys():
                # data might already be processed, restart from raw counts
                mdata.mod[mod].X = mdata[mod].layers["counts"].copy()
            else:
                mdata[mod].layers["counts"] = mdata[mod].X.copy()
        full_adatas = {mod: AnnData(X=mdata[mod].X) for mod in mdata.mod.keys()}
        for mod in mdata.mod.keys():
            full_adatas[mod].var_names = mdata[mod].var_names
            full_adatas[mod].obs_names = mdata[mod].obs_names
        mod_adatas = {"RNA": full_adatas["rna"][self.x_pair_mask]}
        mod_adatas[self.mod2.upper()] = full_adatas[self.mod2][self.y_pair_mask]
        bridge = MuData(mod_adatas)
        mod1_adata = full_adatas["rna"][~self.x_pair_mask].copy()
        mod2_adata = full_adatas[self.mod2][~self.y_pair_mask].copy()
        mod1_adata.obs["celltype"] = mdata["rna"][~self.x_pair_mask].obs["celltype"]
        mod2_adata.obs["celltype"] = mdata[self.mod2][~self.y_pair_mask].obs["celltype"]
        bridge.write(os.path.join(self.save_dir, "bridge.h5mu"))
        mod1_adata.write(os.path.join(self.save_dir, "mod1.h5ad"))
        mod2_adata.write(os.path.join(self.save_dir, "mod2.h5ad"))

    def run(self):
        # use R conda environment and temporarily modify PATH for the subprocess call
        conda_env_path = "/pasteur/zeus/projets/p02/ml4ig_hot/Users/jsamaran/miniforge3/envs/rseurat_env/bin"
        env = os.environ.copy()
        env["PATH"] = f"{conda_env_path}:{env['PATH']}"
        _ = subprocess.call(
            "Rscript --vanilla ./benchmark/baselines/Seurat.R {} {} {}"
            .format(self.mod2.upper(), self.save_dir, self.seed),
            shell=True, env=env)
        if self.rm_data:
            for file in ["bridge.h5mu",
                         "mod1.h5ad",
                         "mod2.h5ad"]:
                os.remove(os.path.join(self.save_dir, file))
