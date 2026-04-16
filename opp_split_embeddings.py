import os
import argparse
from benchmark.opp_prepro_utils import get_exct, get_pca_harmony, get_scvi

if __name__ == "__main__":
    parser = argparse.ArgumentParser('Running experiment')
    parser.add_argument('--dataset', type=str, help='either multi_opp or cite_opp')
    parser.add_argument('--test', action='store_true',
                        help='if set, will run the script in test mode')
    args = parser.parse_args()
    if args.dataset not in ["multi_opp", "cite_opp"]:
        raise ValueError("Dataset must be either multi_opp or cite_opp, "
                         f"not {args.dataset}")
    tr_ratios = ["smallest", 0.05, 0.1, 0.2, 0.4, 0.7, 1.]
    latent_dims = [16, 32, 64]
    max_time = "04:00:00"
    qos_dev = False
    if args.test:
        tr_ratios = [0.05]
        latent_dims = [16]
        max_time = "00:30:00"
        qos_dev = True
    test_suffix = "_test" if args.test else ""
    data_folder = f"data/{args.dataset}_embeddings{test_suffix}"
    os.makedirs(data_folder, exist_ok=True)
    log_folder = os.path.join(data_folder, "slurm_logs")
    os.makedirs(log_folder, exist_ok=True)
    cpu_executor = get_exct(log_path=log_folder,
                            use_gpu=False,
                            max_time=max_time, cpus_per_task=20,
                            job_name="process_embeddings",
                            depending_jobs=None, cluster="jz", mem=100_000,
                            jz_gpu_partition=None,
                            qos_dev=qos_dev)
    gpu_executor = get_exct(log_path=log_folder,
                            use_gpu=True,
                            max_time=max_time, cpus_per_task=10,
                            job_name="process_embeddings",
                            depending_jobs=None, cluster="jz", mem=100_000,
                            jz_gpu_partition="#SBATCH -C v100-32g",
                            qos_dev=qos_dev)
    for tr_frac in tr_ratios:
        os.makedirs(os.path.join(data_folder, f"tr_frac_{tr_frac}"),
                    exist_ok=True)
        if "multi" in args.dataset:
            dataset_path = "data/openproblems_ready.h5mu"
            modalities = ["rna", "atac"]
            train_batches = ["s4d8", "s1d2", "s2d1", "s3d6", "s3d7", "s1d3", "s2d5"]
        else:
            dataset_path = "data/cite_opp_ready.h5mu"
            modalities = ["rna", "adt"]
            train_batches = ["s3d7", "s3d1", "s2d5", "s2d2", "s1d3", "s4d1", "s4d8"]
        for modality in modalities:
            save_dir = os.path.join(data_folder, f"tr_frac_{tr_frac}/{modality}")
            os.makedirs(save_dir, exist_ok=True)
            if modality == "rna":
                n_hvg = 4000
            else:
                n_hvg = None
            cpu_executor.submit(get_pca_harmony, **{"dataset_path": dataset_path,
                                                    "tr_fraction": tr_frac,
                                                    "train_batches": train_batches,
                                                    "test_mode": args.test,
                                                    "modality": modality,
                                                    "save_dir": save_dir,
                                                    "n_hvg": n_hvg,
                                                    "recompute_pca": True
                                                    })
            if modality != "adt":
                for n_latent in latent_dims:
                    gpu_executor.submit(get_scvi, **{"dataset_path": dataset_path,
                                                     "tr_fraction": tr_frac,
                                                     "train_batches": train_batches,
                                                     "test_mode": args.test,
                                                     "modality": modality,
                                                     "n_latent": n_latent,
                                                     "save_dir": save_dir})