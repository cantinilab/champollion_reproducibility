import submitit
import os
from omegaconf import OmegaConf
import contextlib

from benchmark.grid_utils import format_run_cfgs
from benchmark.run_wraps import prepro_wrap, IOT_wrap, post_clean_wrap, baseline_wrap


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
            slurm_params.update({"partition": "prepost", "cpus-per-task": 2})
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


def submit_baseline_wrap(exp_root_path, baseline, split_data_dict, baseline_exct,
                         run_cfg, seeds, cluster):
    os.mkdir(os.path.join(exp_root_path, f"run_{baseline}"))
    run_jobs = dict()
    for split_name, data_path in split_data_dict.items():
        split_dir = os.path.join(exp_root_path, f"run_{baseline}", split_name)
        os.mkdir(split_dir)
        for seed in seeds:
            save_path = os.path.join(split_dir, f"seed_{seed}")
            os.mkdir(save_path)
            run_jobs[save_path] = (
                baseline_exct.submit(baseline_wrap,
                                     **{"baseline": baseline,
                                        "save_path": save_path,
                                        "data_path": data_path,
                                        "split_name": split_name,
                                        "run_cfg": run_cfg,
                                        "seed": seed,
                                        "cluster_name": cluster}))
    return run_jobs


def submit_run_iot_wrap(run_cfgs, exct, exp_root_path, split_data_dict, seeds,
                        cluster_name, use_gpu):
    iot_jobs = dict()
    with exct.batch():
        for iot_cfg_name, iot_cfg in run_cfgs.items():
            root_path_iot = os.path.join(exp_root_path, iot_cfg_name)
            os.mkdir(root_path_iot)
            for split_name, data_path in split_data_dict.items():
                split_dir = os.path.join(root_path_iot, split_name)
                os.mkdir(split_dir)
                for seed in seeds:
                    save_path = os.path.join(split_dir, f"seed_{seed}")
                    os.mkdir(save_path)
                    iot_jobs[save_path] = exct.submit(IOT_wrap,
                                                      **{"run_cfg": iot_cfg,
                                                         "save_path": save_path,
                                                         "seed": seed,
                                                         "split_name": split_name,
                                                         "cluster_name": cluster_name,
                                                         "use_gpu": use_gpu,
                                                         "data_path": data_path}
                                                      )

    return iot_jobs


def set_exp_dir(data_name, exp_name):
    ds_dir = os.path.join("exp_results", data_name)
    if not os.path.exists(ds_dir):
        os.mkdir(ds_dir)
    k = 0
    save_name = "{}_v{}".format(exp_name, k)
    while os.path.exists(os.path.join(ds_dir, save_name)):
        k += 1
        save_name = "{}_v{}".format(exp_name, k)
    return os.path.join(ds_dir, save_name)


def full_exp_wrap(exp_root_path, cfg, data_name, prepro_time, use_gpu, cluster,
                  iot_time, baseline_time, mem, cpus_per_task, jz_gpu_partition,
                  qos_dev, run_baselines, prepared_splits, seeds):
    if len(prepared_splits) == 0:
        # get prepro executor
        prepro_exct = get_exct(log_path=os.path.join(exp_root_path,
                                                     "prepro_slurm_logs"),
                               use_gpu=False, max_time=prepro_time, cluster=cluster,
                               job_name="prepro", mem=mem)
        prepro_job = [prepro_exct.submit(prepro_wrap,
                                         **{"data_name": data_name,
                                            "exp_root_path": exp_root_path,
                                            "cfg": cfg,
                                            "process": len(run_baselines) == 0})]
        cfg_splits = list(cfg.preprocessing.splits.keys())
        if len(cfg_splits) > 1:
            raise ValueError("Only one split is allowed for the preprocessing step")
        split_data_dict = {cfg_splits[0]: os.path.join(exp_root_path,
                                                    "data_processed.h5mu")}
    else:
        split_data_dict = dict()
        for split_name in prepared_splits:
            data_path = os.path.join("data", data_name, f"{split_name}.h5mu")
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Already processed data not found at "
                                        f"{data_path}")
            split_data_dict[split_name] = data_path
        prepro_job = None
        cfg.clean.rm_data = False
    if len(run_baselines) > 0:
        for baseline in run_baselines:
            assert baseline in ["midas", "seurat", "scconfluence", "scmomat",
                                "multivi"], \
                f"Baseline {baseline} not supported"
        save_cfg = cfg.copy()
        del save_cfg.run.iOT
        del save_cfg.run.input_choice
        del save_cfg.grid
        del save_cfg.variants
        run_cfgs = {f"run_{baseline}": OmegaConf.create({"rm_data": True,
                                                         "eval": cfg.run.eval})
                    for baseline in run_baselines}
        run_jobs = dict()
        for baseline in run_baselines:
            OmegaConf.save(run_cfgs, os.path.join(exp_root_path, "run_cfgs.yml"))

            # add preprocessing params to run cfg so that they are logged
            for run_cfg_name, run_cfg in run_cfgs.items():
                for key, val in cfg.preprocessing.items():
                    run_cfg[key] = val

            baseline_exct = get_exct(log_path=os.path.join(exp_root_path,
                                                           f"{baseline}_slurm_logs"),
                                     use_gpu=(baseline != "seurat"),
                                     max_time=baseline_time[baseline],
                                     cluster=cluster,
                                     depending_jobs=prepro_job,
                                     job_name=baseline,
                                     cpus_per_task=cpus_per_task,
                                     jz_gpu_partition=jz_gpu_partition,
                                     mem=mem,
                                     qos_dev=qos_dev)
            baseline_jobs = submit_baseline_wrap(exp_root_path=exp_root_path,
                                                 baseline=baseline,
                                                 split_data_dict=split_data_dict,
                                                 baseline_exct=baseline_exct,
                                                 run_cfg=run_cfgs[f"run_{baseline}"],
                                                 seeds=seeds,
                                                 cluster=cluster)
            run_jobs.update(baseline_jobs)
    else:
        save_cfg = cfg.copy()
        run_cfgs = format_run_cfgs(cfg)
        OmegaConf.save(run_cfgs, os.path.join(exp_root_path, "run_cfgs.yml"))

        # add preprocessing params to run cfg so that they are logged
        if len(prepared_splits) == 0:
            for run_cfg_name, run_cfg in run_cfgs.items():
                for key, val in cfg.preprocessing.items():
                    run_cfg[key] = val
        # get iot executor (only one, depends on prepro job only)
        iot_exct = get_exct(log_path=os.path.join(exp_root_path, "iot_slurm_logs"),
                            use_gpu=use_gpu, max_time=iot_time, cluster=cluster,
                            depending_jobs=prepro_job, job_name="iot",
                            cpus_per_task=cpus_per_task, mem=mem,
                            jz_gpu_partition=jz_gpu_partition, qos_dev=qos_dev)
        run_jobs = submit_run_iot_wrap(run_cfgs=run_cfgs,
                                       exct=iot_exct,
                                       exp_root_path=exp_root_path,
                                       split_data_dict=split_data_dict,
                                       seeds=seeds,
                                       cluster_name=cluster,
                                       use_gpu=use_gpu)
    OmegaConf.save(save_cfg, os.path.join(exp_root_path, "cfg.yml"))

    post_clean_exct = get_exct(log_path=os.path.join(exp_root_path,
                                                     "post_clean_slurm_logs"),
                               use_gpu=False, max_time="00:10:00", cluster=cluster,
                               mem=mem, job_name="post_clean",
                               depending_jobs=list(run_jobs.values()))
    post_clean_exct.submit(post_clean_wrap, **{"root_path": exp_root_path,
                                               "split_data_dict": split_data_dict,
                                               "run_jobs_dict": run_jobs,
                                               "save_split": len(prepared_splits) == 0,
                                               **cfg.clean})


