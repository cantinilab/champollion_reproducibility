#!/usr/bin/env python3
"""Compute the mouse-cortex CHAMPOLLION LTA used in the benchmark and ablations.

After fitting with configs/MOp.yaml and configs/MOp_main.yaml:
    python evaluate_mop_lta.py --experiment exp_results/MOp/bench_us_v0

The saved run_cfgs.yml and meta_cfg.yml identify the fitted model and seeds.
Set --data for a different location of batch_145_hvg.h5mu. The default CPU,
float32 evaluation follows the five-seed analysis used for the paper; CUDA
can be requested with --device cuda. A is loaded without fitting.

The paper_evaluation section of configs/MOp.yaml sets reference tau=0.5.
For ablations, use --config configs/ablations/mop/MOp.yaml and select the
fitted --variant. --reference-tau 1 evaluates balanced transport on the
same fitted A; it does not change training or the original pipeline outputs.
Each direction has its own plan with query tau=1. All unpaired query cells
are scored, including types absent from the reference. Per-seed LTA is the
equal-weight mean of the two directional accuracies; the figure reports
the median across seeds with sample standard deviation (ddof=1).

Outputs include directional_lta.csv, per_seed_lta.csv and summary.csv in
the experiment's lta_tau_check folder, or --output. Existing output folders
are never overwritten. The fitting pipeline's original results.pkl contains
balanced predictions; use this script's results for the paper comparison.
"""

import argparse
import contextlib
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch


ROOT = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=Path("exp_results/MOp/bench_us_v0"))
    parser.add_argument("--data", type=Path, default=Path("data/MOp/batch_145_hvg.h5mu"))
    parser.add_argument("--config", type=Path, default=Path("configs/MOp.yaml"))
    parser.add_argument("--variant", default="iot-")
    parser.add_argument("--reference-tau", type=float,
                        help="Override paper_evaluation.reference_tau for this evaluation only")
    parser.add_argument("--seeds", type=int, nargs="+", help="Default: all seeds in the saved meta_cfg.yml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    experiment = (ROOT / args.experiment).resolve()
    data = (ROOT / args.data).resolve()
    config_path = (ROOT / args.config).resolve()
    output = ((ROOT / args.output).resolve() if args.output is not None
              else experiment / "lta_tau_check")
    if output.exists():
        raise FileExistsError(f"Choose a new --output; folder already exists: {output}")
    meta = OmegaConf.load(experiment / "meta_cfg.yml")
    configs = OmegaConf.load(experiment / "run_cfgs.yml")
    preset = OmegaConf.load(config_path)
    from benchmark.grid_utils import format_run_cfgs
    expected_configs = format_run_cfgs(preset)
    if args.variant not in expected_configs:
        raise ValueError(f"Variant {args.variant!r} is not defined by {config_path}")
    expected_cfg = expected_configs[args.variant]
    cfg = configs[args.variant]
    seeds = list(meta.seeds) if args.seeds is None else args.seeds
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(meta.seeds):
        raise ValueError("Select distinct seeds present in the saved meta_cfg.yml")
    if list(meta.ds) != ["MOp"] or list(meta.prepared_splits) != ["batch_145_hvg"]:
        raise ValueError("Expected the prepared MOp batch_145_hvg experiment")
    if meta.test_mode or cfg.get("test_mode", False):
        raise ValueError("The supplied experiment is a test-mode run")
    for key in ("input_choice",):
        if cfg[key] != expected_cfg[key]:
            raise ValueError(f"Fitted {key} differs from the published MOp configuration")
    for key in ("optim_method", "problem", "train"):
        if cfg.iOT[key] != expected_cfg.iOT[key]:
            raise ValueError(f"Fitted iOT.{key} differs from the published MOp configuration")
    evaluation = preset.paper_evaluation
    tau = float(evaluation.reference_tau if args.reference_tau is None else args.reference_tau)
    max_iter_sink = int(evaluation.max_iter_sink)
    sink_tol = float(evaluation.sink_tol)
    log_n_steps = int(evaluation.log_n_steps)
    if not 0 < tau <= 1 or not 0 < sink_tol < 1 or min(max_iter_sink, log_n_steps) < 1:
        raise ValueError("Use 0 < reference_tau <= 1, 0 < sink_tol < 1 and positive iteration settings")
    split = meta.prepared_splits[0]
    matrices = {seed: experiment / args.variant / split / f"seed_{seed}" / "A.npy"
                for seed in seeds}
    sources = [data, config_path, experiment / "meta_cfg.yml", experiment / "run_cfgs.yml",
               Path(__file__), ROOT / "semipaired/trainer/adam_full_trainer.py",
               ROOT / "benchmark/run_wraps.py", *matrices.values()]
    source_hashes = {str(path): checksum(path) for path in sources}

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from benchmark.run_wraps import load_inputs, get_problem_and_trainer, transport_annotations
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    prediction_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    prediction_cfg.iOT.problem.use_keops = False
    prediction_cfg.iOT.train.wandb_log = False
    prediction_cfg.iOT.train.sink_tol = sink_tol
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / Path(__file__).name)
    OmegaConf.save(cfg, output / "fitted_run_config.yml")
    OmegaConf.save(prediction_cfg, output / "prediction_model_config.yml")
    manifest = dict(
        seeds=seeds, taus=[tau], sink_tol=sink_tol, max_iter_sink=max_iter_sink,
        log_n_steps=log_n_steps, refit=False, device=args.device, dtype="float32",
        threads=args.threads, direction_definition="source of labels -> query modality",
        population="all held-out queries, including types absent from reference",
        directions={"atac_to_rna": {"tau_x": 1., "tau_y": tau},
                    "rna_to_atac": {"tau_x": tau, "tau_y": 1.}},
        LTA="equal-weight mean of directional accuracies", seed_summary="median",
        std_ddof=1, source_sha256=source_hashes,
        A_sha256={str(seed): source_hashes[str(path)] for seed, path in matrices.items()},
        software_versions={name: version(name) for name in
                           ["torch", "numpy", "pandas", "anndata", "mudata"]},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "load.log").open("w") as log, contextlib.redirect_stdout(log):
        (_, modalities, full_labels, prior, X, Y, mx, my, xp, yp, device) = load_inputs(
            prediction_cfg.input_choice, data, use_gpu=args.device == "cuda",
            use_keops=False, lbl_names=["celltype"])
        if modalities != ["rna", "atac"] or len(xp) or len(yp):
            raise ValueError("Expected RNA/ATAC with no held-out ground-truth pairs")
        labels = [np.asarray(full_labels[axis]["celltype"])[~mask].astype(str)
                  for axis, mask in zip(["x", "y"], [mx, my])]
        if [len(values) for values in labels] != [14249, 3512] or int(mx.sum()) != 10309 or int(my.sum()) != 10309:
            raise ValueError("Cell counts differ from the published MOp experiment")
        model, trainer = get_problem_and_trainer(prediction_cfg.iOT, X, Y, mx, my, prior)
    del X, Y, prior
    # Prediction uses only the original held-out cost, with its normalization fixed.
    trainer.prior_cost["train"] = None
    trainer.X_paired = trainer.Y_paired = None
    trainer.train_mode = False
    gc.collect()
    rows = []
    for seed, matrix_path in matrices.items():
        A = torch.as_tensor(np.load(matrix_path, allow_pickle=False), dtype=torch.float32, device=device)
        if tuple(A.shape) != (model.d_x, model.d_y) or not torch.isfinite(A).all():
            raise ValueError(f"Invalid A for seed {seed}")
        model.params["u"], model.params["v"] = A, torch.ones_like(A)
        model.eval()
        cost = model.get_full_cost(trainer.X_unpaired, trainer.Y_unpaired,
                                   trainer.prior_cost["test"]).cpu()
        if not torch.isfinite(cost).all():
            raise ValueError(f"Non-finite cost for seed {seed}")
        for direction, query, tx, ty in [("atac_to_rna", 0, 1., tau),
                                          ("rna_to_atac", 1, tau, 1.)]:
            started = time.monotonic()
            trainer.logs = {}
            with (output / f"seed_{seed}_{direction}.log").open("w") as log, contextlib.redirect_stdout(log):
                trainer.predict(model, tau_x=tx, tau_y=ty,
                                max_iter_sink=max_iter_sink, log_n_steps=log_n_steps)
            error = float(trainer.logs["test_err_x"][-1])
            plan = model.get_plan(cost, trainer.test_f.cpu(), trainer.test_g.cpu(),
                                  n_x=len(labels[0]), n_y=len(labels[1])).numpy()
            query_plan = plan if query == 0 else plan.T
            mass = query_plan.sum(axis=1)
            if not np.isfinite(plan).all() or not (mass > 0).all():
                raise ValueError(f"Invalid query mass: seed {seed}, {direction}")
            predicted = transport_annotations(query_plan, labels[1-query], False, "cpu")
            accuracy = float(np.mean(predicted == labels[query]))
            rows.append(dict(
                seed=seed, tau=tau, direction=direction, tau_x=tx, tau_y=ty,
                accuracy=accuracy, n_query=len(labels[query]),
                absent_reference_type_queries=int((~np.isin(labels[query], labels[1-query])).sum()),
                converged=error < trainer.sink_tol, sinkhorn_checked_error=error,
                sinkhorn_iterations=min(len(trainer.logs["test_err_x"]) * log_n_steps, max_iter_sink),
                query_marginal_l1=float(np.abs(mass - 1 / len(mass)).sum()),
                prediction_seconds=time.monotonic() - started,
            ))
            pd.DataFrame(rows).to_csv(output / "directional_lta.csv", index=False)
            if not rows[-1]["converged"]:
                raise RuntimeError(f"Prediction did not converge: seed {seed}, {direction}; see the saved log and scores")
            print(f"seed={seed}, {direction}: LTA={accuracy:.8f}", flush=True)
            del plan, query_plan
        del cost
        gc.collect()
    frame = pd.DataFrame(rows)
    per_seed = frame.pivot(index=["seed", "tau"], columns="direction", values="accuracy").reset_index()
    per_seed["LTA"] = per_seed[["atac_to_rna", "rna_to_atac"]].mean(axis=1)
    per_seed.to_csv(output / "per_seed_lta.csv", index=False)
    summary = per_seed.groupby("tau").LTA.agg(["count", "median", "mean", "std"])
    summary.to_csv(output / "summary.csv")
    if any(checksum(Path(path)) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("An input changed during evaluation")
    (output / "completed.json").write_text(json.dumps(dict(
        completed_directional_scores=len(frame), all_converged=bool(frame.converged.all()),
        source_files_unchanged=True), indent=2) + "\n")
    print(summary.to_string(), flush=True)
    print(f"Saved paper LTA results to {output}", flush=True)


if __name__ == "__main__":
    main()
