import os
from pathlib import Path
import shlex
import subprocess

from anndata import AnnData
from mudata import MuData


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
        conda_env_path = "/pasteur/helix/projects/ml4ig_hot/Users/jsamaran/miniforge3/envs/rseurat_env_helix/bin"
        rscript = os.environ.get("SEURAT_RSCRIPT", os.path.join(conda_env_path, "Rscript"))
        env = os.environ.copy()
        env["PATH"] = f"{os.path.dirname(rscript)}:{env.get('PATH', '')}"
        save_dir = Path(self.save_dir).resolve()
        log_path = save_dir / "seurat.log"
        command = [
            rscript, "--vanilla", str(Path(__file__).with_name("Seurat.R").resolve()),
            self.mod2.upper(), str(save_dir), str(self.seed),
        ]
        print(f"Seurat R output: {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"Command: {shlex.join(command)}\nWorking directory: {Path.cwd()}\n\n")
            log.flush()
            try:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT,
                    env=env, check=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                log.write(f"\nSeurat R execution failed: {exc}\n")
                raise RuntimeError(
                    f"Seurat R execution failed: {exc}. "
                    f"See {log_path}. Exported inputs were kept."
                ) from exc
            log.write("\nSeurat R completed successfully (exit code 0).\n")
        if self.rm_data:
            for file in ["bridge.h5mu",
                         "mod1.h5ad",
                         "mod2.h5ad"]:
                os.remove(os.path.join(self.save_dir, file))
