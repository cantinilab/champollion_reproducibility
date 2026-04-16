import numpy as np
import scanpy as sc
import muon as mu
import os
import pandas as pd
import scvi
import harmonypy as hm
import submitit
import contextlib


class Local_exct:
    def __init__(self, folder):
        os.mkdir(folder)

    def submit(self, func, **kwargs):
        return func(**kwargs)

    @contextlib.contextmanager
    def batch(self):
        yield


def get_exct(log_path, use_gpu, max_time, cpus_per_task=10, job_name="sp",
             depending_jobs=None, cluster="jz", mem=None, jz_gpu_partition=None,
             qos_dev=True):
    """
    exact copy of benchmark/submit.py in order to avoid having to import all modules
    from submit.py that might not be compatible with the scvi environment
    """
    # Initialize the executor.

    if cluster == "local":
        return Local_exct(folder=log_path)
    executor = submitit.AutoExecutor(folder=log_path)

    # Add basic parameters.
    slurm_params = {
        "ntasks-per-node": 1,
        "hint": "nomultithread",
    }

    # Add slurm params specific to the partition chosen
    slurm_setup = []
    if cluster == "jz":
        if jz_gpu_partition is not None and "a100" in jz_gpu_partition:
            account = "izc@a100"
            gpu_qos = "qos_gpu_a100-t3"
            if qos_dev:
                gpu_qos = "qos_gpu_a100-dev"
        else:
            account = "izc@v100"
            gpu_qos = "qos_gpu-t3"
            if qos_dev:
                gpu_qos = "qos_gpu-dev"
        if use_gpu:
            if jz_gpu_partition.startswith("#SBATCH -C"):
                slurm_setup.append(jz_gpu_partition)
            else:
                slurm_params.update({"partition": jz_gpu_partition})
            slurm_params.update({"distribution": "block:block", "gres": "gpu:1",
                                 "qos": gpu_qos,
                                 "cpus-per-task": cpus_per_task})
        else:
            slurm_params.update({"partition": "prepost", "cpus-per-task": 5})
        slurm_params.update({"account": account})
    elif cluster == "pasteur":
        if use_gpu:
            slurm_params.update({"distribution": "block:block", "gres": "gpu:A100:1",
                                 "qos": "fast" if qos_dev else "gpu",
                                 "cpus-per-task": cpus_per_task,
                                 "partition": "gpu"})
        else:
            slurm_params.update({"partition": "ml4ig", "qos": "fast"})
        if mem is not None:
            slurm_params.update({"mem": mem})

    # jobs that need to be finished before executing
    if depending_jobs is not None:
        depending_jobs = [str(job.job_id) for job in depending_jobs]
        slurm_params["dependency"] = "afterany:{}".format(",".join(depending_jobs))

    executor.update_parameters(
        # timeout_min=30,
        slurm_job_name=job_name,
        slurm_time=max_time,
        slurm_additional_parameters=slurm_params,
        slurm_setup=slurm_setup,
    )
    return executor


def get_tr_names(mdata, tr_frac, tr_batches, seed=42):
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


def get_adata(tr_fraction, modality, train_batches, dataset_path, test_mode=False):
    mdata = mu.read(dataset_path)
    mdata.obs[["batch", "celltype"]] = mdata["rna"].obs[["batch", "celltype"]].copy()
    test_batches = [b for b in mdata["rna"].obs["batch"].unique() if
                    b not in train_batches]
    tr_obs = get_tr_names(mdata=mdata,
                          tr_frac=tr_fraction,
                          tr_batches=train_batches,
                          seed=42)
    test_obs = list(mdata[mdata.obs["batch"].isin(test_batches)].obs_names)
    adata = mdata[modality][tr_obs + test_obs].copy()
    if test_mode:
        adata = adata[:1000, :].copy()
    adata.layers["counts"] = adata.X.copy()
    return adata


def get_pca_harmony(dataset_path, tr_fraction, train_batches, test_mode, modality,
                    save_dir, n_hvg, recompute_pca):
    adata = get_adata(dataset_path=dataset_path, tr_fraction=tr_fraction,
                      modality=modality, test_mode=test_mode,
                      train_batches=train_batches)
    path_pca = os.path.join(save_dir, "PCA.csv")
    if recompute_pca:
        if modality in ["rna", "atac"]:
            sc.pp.normalize_total(adata, target_sum=None)
            sc.pp.log1p(adata)
            if n_hvg is not None:
                sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=n_hvg,
                                            subset=True)
        else:
            mu.prot.pp.clr(adata, axis=1)
        adata.layers["scaled"] = adata.X.copy()
        sc.pp.scale(adata, layer="scaled")
        embeddings = sc.tl.pca(adata.layers["scaled"],
                               n_comps=50)
        pcas = pd.DataFrame(embeddings,
                            index=adata.obs_names,
                            columns=[f"PC{k + 1}" for k in range(50)]
                            )
        pcas.to_csv(path_pca)
    else:
        pcas = pd.read_csv(path_pca, index_col=0).loc[adata.obs_names]
    harmonies = hm.run_harmony(data_mat=pcas.values, meta_data=adata.obs,
                               vars_use=["batch"]).Z_corr.T
    harmonies = pd.DataFrame(harmonies, index=adata.obs_names,
                             columns=[f"H_{k + 1}" for k in range(50)])
    harmonies.to_csv(os.path.join(save_dir, "harmony.csv"))


def get_scvi(dataset_path, tr_fraction, train_batches, test_mode, modality, n_latent,
             save_dir):
    adata = get_adata(dataset_path=dataset_path, tr_fraction=tr_fraction,
                      modality=modality, test_mode=test_mode,
                      train_batches=train_batches)
    scvi.settings.seed = 0
    if modality == "rna":
        sc.pp.filter_genes(adata, min_counts=100)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata.raw = adata  # freeze the state in `.raw`
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=4000,
            span=0.5,
            subset=True,
            layer="counts",
            flavor="seurat_v3",
            batch_key="batch",
        )
        scvi.model.SCVI.setup_anndata(
            adata,
            layer="counts",
            categorical_covariate_keys=["batch"],
        )
        model = scvi.model.SCVI(adata, n_layers=2, n_latent=n_latent,
                                gene_likelihood="nb")
    elif modality == "atac":
        print("# regions before filtering:", adata.shape[-1])
        min_cells = int(adata.shape[0] * 0.02)
        sc.pp.filter_genes(adata, min_cells=min_cells)
        print("# regions after filtering:", adata.shape[-1])
        scvi.model.PEAKVI.setup_anndata(adata)
        model = scvi.model.PEAKVI(adata, n_latent=n_latent)
    else:
        raise ValueError("Modality not supported for scVI: {}".format(modality))
    model.train()
    embeddings = model.get_latent_representation()
    pd.DataFrame(embeddings,
                 index=adata.obs_names,
                 columns=[f"dim_{k+1}" for k in range(n_latent)]
                 ).to_csv(os.path.join(save_dir, f"scvi_{n_latent}.csv"))
