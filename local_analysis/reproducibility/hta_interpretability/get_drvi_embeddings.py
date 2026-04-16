import os
import anndata as ad
import pandas as pd
import drvi
from drvi.model import DRVI
import submitit
from argparse import ArgumentParser

save_folder = "../data/hta/"

# Environment disclaimer
# Since the jax requirement was creating compatibility issues with out other installed packages, we created a separate environment with just DRVI to run this script

def run_drvi(run_name, data_path, layer, save_path, n_epochs, gene_likelihood, dim_model, batch_key, n_latent=128):
    adata = ad.read_h5ad(data_path)

    # Setup data
    DRVI.setup_anndata(
        adata,
        # DRVI accepts count data by default.
        # Do not forget to change gene_likelihood if you provide a non-count data.
        layer=layer,
        # Always provide a list. DRVI can accept multiple covariates.
        categorical_covariate_keys=[batch_key],
        # DRVI accepts count data by default.
        # Set to false if you provide log-normalized data and use normal distribution (mse loss).
        is_count_data=True,
    )
    model = DRVI(
        adata,
        n_latent=n_latent,
        gene_likelihood=gene_likelihood,
        # For encoder and decoder dims, provide a list of integers.
        encoder_dims=[dim_model, dim_model],
        decoder_dims=[dim_model, dim_model],
    )

    # train the model
    model.train(
        max_epochs=n_epochs,
        early_stopping=False,
        early_stopping_patience=20,
        plan_kwargs={
            "n_epochs_kl_warmup": n_epochs,
        },
    )
    # save the model
    model.save(os.path.join(save_path, f"drvi_model_{run_name}"), overwrite=True)
    embeddings = model.get_latent_representation()
    df = pd.DataFrame(embeddings, index=adata.obs.index)
    df.to_csv(os.path.join(save_path, f"drvi_{run_name}_embeddings.csv"))

def main():
    parser = ArgumentParser()
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    executor = submitit.AutoExecutor(folder=os.path.join(save_folder, "logs_drvi"))
    account = "izc@a100"
    gpu_qos = "qos_gpu_a100-t3"
    slurm_params = {
        "ntasks-per-node": 1,
        "hint": "nomultithread",
    }
    slurm_setup = []
    max_time = "20:00:00"
    n_epochs = 400
    if args.test:
        gpu_qos = "qos_gpu_a100-dev"
        max_time = "01:00:00"
        n_epochs = 1
    slurm_setup.append("#SBATCH -C a100")
    slurm_params.update({"distribution": "block:block", "gres": "gpu:1",
                         "qos": gpu_qos, "account": account,
                         "cpus-per-task": 8})
    executor.update_parameters(
        # timeout_min=30,
        slurm_job_name="drvi_run",
        slurm_time=max_time,
        slurm_additional_parameters=slurm_params,
        slurm_setup=slurm_setup,
    )

    executor.submit(run_drvi, **{"run_name": "rna_4000",
                                 "data_path": os.path.join(save_folder, "drvi_rna_4000.h5ad"),
                                 "layer": "counts",
                                 "save_path": save_folder,
                                 "n_epochs": n_epochs,
                                 "gene_likelihood": "pnb_softmax",
                                 "dim_model": 128,
                                 "batch_key": "batch",
                                 "n_latent": 128
                                 })

    executor.submit(run_drvi, **{"run_name": "atac",
                                 "data_path": os.path.join(save_folder, "drvi_atac.h5ad"),
                                 "layer": "fragments",
                                 "save_path": save_folder,
                                 "n_epochs": n_epochs,
                                 "gene_likelihood": "poisson_orig",
                                 "dim_model": 256,
                                 "batch_key": "gem_id",
                                 "n_latent": 128
                                 })

if __name__ == "__main__":
    main()