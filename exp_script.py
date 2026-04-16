import os
from omegaconf import OmegaConf

from benchmark.submit import full_exp_wrap, set_exp_dir

with open("benchmark/cluster_name.txt") as f:
    cluster_name = f.read()[:-1]

meta_cfg = OmegaConf.load("configs/main.yaml")

save_paths = {}
for data_name in meta_cfg.ds:
    # create exp_root_path
    exp_root_path = set_exp_dir(data_name=data_name, exp_name=meta_cfg.exp_name)
    os.mkdir(exp_root_path)
    save_paths[data_name] = exp_root_path

# create description to link the experiments
description = meta_cfg.description
if len(meta_cfg.ds) > 1:
    description += "\n this experiment was run on the following datasets:"
    for data_name in meta_cfg.ds:
        location = save_paths[data_name].split("/")[-1]
        description += f"\n {data_name} saved in {location}"

baselines = meta_cfg.run_baselines
if "seurat" in baselines and cluster_name != "pasteur":
    raise ValueError("Seurat can only be run on maestro (pasteur) for now")

for data_name in meta_cfg.ds:
    print(f"Running experiment saved in {save_paths[data_name]}")
    cfg_data_name = data_name
    if data_name.startswith("pbmc"):
        cfg_data_name = "pbmc"
    cfg = OmegaConf.load(f"configs/{cfg_data_name}.yaml")
    meta_cfg.description = description
    OmegaConf.save(meta_cfg, os.path.join(save_paths[data_name], "meta_cfg.yml"))
    cfg.run.test_mode = meta_cfg.test_mode
    full_exp_wrap(exp_root_path=save_paths[data_name], cfg=cfg, data_name=data_name,
                  cluster=cluster_name, use_gpu=meta_cfg.use_gpu,
                  prepared_splits=meta_cfg.prepared_splits, seeds=meta_cfg.seeds,
                  run_baselines=baselines, **cfg.slurm)
