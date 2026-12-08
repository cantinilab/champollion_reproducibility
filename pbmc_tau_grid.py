#!/usr/bin/env python3
"""Reproduce the PBMC composition experiment in Supplementary Figure 3a.

From the repository root:
    python pbmc_tau_grid.py --prepare-only
    python pbmc_tau_grid.py

Set input paths in configs/pbmc_composition.yaml or pass --data and --run-dir.
The input is the original processed PBMC incomplete.h5mu and the fitted
gamma=0.01, seed=822 run, including A.npy and its experiment's run_cfgs.yml.

Preparation saves cells.csv with exact cell identities and nested selection
masks. It reads only H5MU annotations, without copying expression matrices.
The full run recreates the same masks and accepts a preparation-only output
folder; existing prediction results are never overwritten.

Both NK populations are excluded from the held-out sets. RNA classical
monocytes are retained at 0, 25, 50, 75 and 100%, with all other cells fixed.
The original full held-out prior is normalized BEFORE these masks are applied.
A remains fixed. By default, the five published reference taus are evaluated, with
RNA query tau_x=1 and ATAC reference tau_y=tau (ATAC-to-RNA label transfer).

This uses the original sweep's 1000-iteration budget and 1e-5 tolerance, not
the later diagnostic rerun. No model fitting is needed, W&B connection or figure generation is performed.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import yaml


def composition_splits(data, cell_type, seed, percentages):
    """Recreate the original nested masks using only saved cell annotations."""
    import h5py
    import numpy as np
    import pandas as pd
    from anndata.io import read_elem

    names, labels, bridge_labels = [], [], []
    with h5py.File(data, "r") as handle:
        global_obs = read_elem(handle["obs"])
        for mod in ("rna", "atac"):
            obs = read_elem(handle[f"mod/{mod}/obs"])
            paired = global_obs.loc[obs.index, "paired_mask"]
            if not pd.api.types.is_bool_dtype(paired) or paired.isna().any():
                raise ValueError("paired_mask must contain nonmissing booleans")
            train = paired.to_numpy()
            if not obs.index.is_unique or obs.celltype.isna().any():
                raise ValueError("Cell identifiers must be unique and cell types nonmissing")
            names.append(obs.index[~train].to_numpy())
            labels.append(obs.celltype.to_numpy()[~train].astype(str))
            bridge_labels.append(np.unique(obs.celltype.to_numpy()[train]).astype(str))
    expected_types = np.asarray(["classical monocytes", "memory CD4 T cells", "naive CD8 T cells"])
    if any(not np.array_equal(types, expected_types) for types in bridge_labels):
        raise ValueError("Expected the original three bridge cell types in both modalities")
    bridge_types = bridge_labels[0]
    if cell_type not in bridge_types:
        raise ValueError(f"Choose --cell-type from {bridge_types.tolist()}")
    if percentages != [0, 25, 50, 75, 100]:
        raise ValueError("The published experiment uses 0, 25, 50, 75 and 100% retention")

    # Indices are relative to the original held-out arrays, before removing NK.
    base = [np.flatnonzero(np.isin(lbl, bridge_types)) for lbl in labels]
    base_names = [ids[idx] for ids, idx in zip(names, base)]
    base_labels = [lbl[idx] for lbl, idx in zip(labels, base)]
    if any(set(lbl) != set(bridge_types) for lbl in base_labels):
        raise ValueError("Each bridge type must have held-out cells in both modalities")
    order = np.random.default_rng(seed).permutation(
        np.flatnonzero(base_labels[0] == cell_type))
    retained = {}
    for pct in percentages:
        keep = base_labels[0] != cell_type
        keep[order[:len(order) * pct // 100]] = True
        retained[pct] = np.flatnonzero(keep)
    frames = []
    for mod, ids, lbl in zip(("rna", "atac"), base_names, base_labels):
        frame = pd.DataFrame({"modality": mod, "cell_id": ids, "celltype": lbl})
        for pct, idx in retained.items():
            frame[f"retained_{pct}pct"] = (np.isin(np.arange(len(ids)), idx)
                                            if mod == "rna" else True)
        frames.append(frame)
    return dict(base=base, names=base_names, labels=base_labels, retained=retained,
                original_names=names, original_labels=labels, bridge_types=bridge_types,
                cells=pd.concat(frames, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--config", type=Path, default=Path("configs/pbmc_composition.yaml"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cell-type")
    parser.add_argument("--subsample-seed", type=int)
    parser.add_argument("--taus", type=float, nargs="+", help="Reference taus; RNA query tau stays 1")
    parser.add_argument("--max-iter-sink", type=int)
    parser.add_argument("--sink-tol", type=float)
    parser.add_argument("--prepare-only", action="store_true", help="Save subset masks without loading A or solving OT")
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if CUDA is available")
    args = parser.parse_args()
    repo = args.repo.resolve()
    settings = yaml.safe_load((repo / args.config).read_text())
    for key in ("data", "run_dir", "output", "cell_type", "subsample_seed", "taus",
                "max_iter_sink", "sink_tol"):
        if getattr(args, key) is None:
            setattr(args, key, settings[key])
    if settings["direction"] != "atac_to_rna" or settings["query_tau"] != 1:
        parser.error("This published panel fixes RNA query mass and transfers ATAC labels to RNA")
    if not args.taus or any(not 0 < tau <= 1 for tau in args.taus) or len(set(args.taus)) != len(args.taus):
        parser.error("--taus must contain distinct values satisfying 0 < tau <= 1")
    if args.max_iter_sink < 1:
        parser.error("--max-iter-sink must be positive")
    if args.sink_tol is not None and (not math.isfinite(args.sink_tol) or args.sink_tol <= 0):
        parser.error("--sink-tol must be finite and positive")
    data, run_dir, output = [(repo / path).resolve()
                             for path in (args.data, args.run_dir, args.output)]
    os.chdir(repo)  # Native input loading uses repository-relative feature paths.
    sys.path.insert(0, str(repo))

    import numpy as np
    import pandas as pd

    selection = composition_splits(data, args.cell_type, args.subsample_seed,
                                   settings["retained_percentages"])
    composition_settings = dict(
        data=str(data), cell_type=args.cell_type, subsample_seed=args.subsample_seed,
        bridge_types=selection["bridge_types"].tolist(),
        retained_percentages=settings["retained_percentages"], rounding="floor",
    )
    # A previous --prepare-only run can be completed, but results cannot be replaced.
    if output.exists():
        allowed = {"cells.csv", "composition_settings.json"}
        if {path.name for path in output.iterdir()} - allowed:
            raise FileExistsError(f"Output already contains results; choose a new --output: {output}")
        if (output / "cells.csv").exists():
            pd.testing.assert_frame_equal(pd.read_csv(output / "cells.csv"), selection["cells"])
        if (output / "composition_settings.json").exists():
            if json.loads((output / "composition_settings.json").read_text()) != composition_settings:
                raise ValueError("Existing preparation used different data or sampling settings")
    if args.prepare_only:
        output.mkdir(parents=True, exist_ok=True)
        selection["cells"].to_csv(output / "cells.csv", index=False)
        (output / "composition_settings.json").write_text(json.dumps(composition_settings, indent=2) + "\n")
        print(f"Saved nested cell-selection masks: {output / 'cells.csv'}")
        return

    import torch
    from omegaconf import OmegaConf
    from benchmark.metrics import get_acc
    from benchmark.run_wraps import (
        extract_split_data, format_input_data, get_problem_and_trainer, transport_annotations,
    )

    cfg_path = run_dir.parents[2] / "run_cfgs.yml"
    cfg = OmegaConf.load(cfg_path)[run_dir.parents[1].name]
    if (cfg.iOT.optim_method != "adam" or cfg.iOT.problem.regularization != "lasso"
            or cfg.iOT.problem.use_keops or float(cfg.iOT.predict.tau) != 1):
        raise ValueError("Expected the saved dense, Lasso, Adam, balanced-OT run settings")
    if float(cfg.iOT.problem.gamma) != 0.01 or run_dir.name != "seed_822":
        raise ValueError("Expected the requested gamma=0.01, seed=822 run")
    if cfg.get("test_mode", False):
        raise ValueError("The saved configuration is a test-mode run")
    output.mkdir(parents=True, exist_ok=True)
    selection["cells"].to_csv(output / "cells.csv", index=False)
    (output / "composition_settings.json").write_text(json.dumps(composition_settings, indent=2) + "\n")
    shutil.copy2(__file__, output / "script.py")
    OmegaConf.save(cfg, output / "run_config.yml")

    print(f"Writing results and run.log to {output}", flush=True)
    with (output / "run.log").open("w", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), torch.no_grad():
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        torch.manual_seed(822)
        mdata, modalities, mx, my, full_labels, _, _ = extract_split_data(data, ["celltype"])
        if modalities != ["rna", "atac"]:
            raise ValueError(f"Expected RNA then ATAC, got {modalities}")
        bridge_types = selection["bridge_types"]
        for axis, mod, mask, expected_names, expected_labels in zip(
                ("x", "y"), modalities, (mx, my),
                selection["original_names"], selection["original_labels"]):
            np.testing.assert_array_equal(mdata[mod].obs_names[~mask].to_numpy(), expected_names)
            np.testing.assert_array_equal(np.asarray(full_labels[axis]["celltype"])[~mask].astype(str), expected_labels)
        _, prior_data, X, Y = format_input_data(
            mdata, mx, my, cfg.input_choice, device, False, modalities)
        del mdata
        model, trainer = get_problem_and_trainer(cfg.iOT, X, Y, mx, my, prior_data)
        del X, Y, prior_data
        A = torch.as_tensor(np.load(run_dir / "A.npy"), dtype=torch.float32, device=device)
        if tuple(A.shape) != (model.d_x, model.d_y) or not torch.isfinite(A).all():
            raise ValueError("Saved A has an unexpected shape or non-finite values")
        # LassoIOT.get_A() is u*v: multiplying the saved A by one restores it exactly.
        model.params["u"], model.params["v"] = A, torch.ones_like(A)
        model.eval()
        trainer.wandb_log, trainer.train_mode = False, False
        if args.sink_tol is not None:
            trainer.sink_tol = args.sink_tol
        log_n_steps = min(int(settings["log_n_steps"]), args.max_iter_sink)
        if log_n_steps < 1:
            raise ValueError("log_n_steps must be positive")

        base, names, labels, retained = (selection[key] for key in ("base", "names", "labels", "retained"))
        x_base, y_base = trainer.X_unpaired[base[0]], trainer.Y_unpaired[base[1]]
        # Normalize on the original full held-out data, then slice; never refit.
        prior_base = (None if trainer.prior_cost is None else
                      trainer.prior_cost["test"][base[0]][:, base[1]])
        metadata = dict(
            data=str(data), run_dir=str(run_dir), cell_type=args.cell_type,
            bridge_types=bridge_types.tolist(), subsample_seed=args.subsample_seed,
            retained_percentages=list(retained), rounding="floor", device=str(device),
            A_sha256=hashlib.sha256((run_dir / "A.npy").read_bytes()).hexdigest(),
            taus=args.taus, query_tau=1, direction="atac_to_rna", epsilon=float(model.epsilon),
            max_iter_sink=args.max_iter_sink, sink_tol=float(trainer.sink_tol),
            log_n_steps=log_n_steps,
            accuracy_population="query cell type present in opposite modality",
            accuracy_all_queries_population="all held-out queries, including absent reference types",
            direction_definition="source modality of labels -> query modality",
            prior_scale="fixed normalization from original full held-out set",
        )
        (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
        rows = []
        for pct, idx in retained.items():
            trainer.X_unpaired, trainer.Y_unpaired = x_base[idx], y_base
            prior = None if prior_base is None else prior_base[idx]
            trainer.prior_cost = None if prior is None else {"test": prior}
            split_labels = [labels[0][idx], labels[1]]
            # Reuse this cost for CPU plan reconstruction, without retaining a GPU copy.
            cost = model.get_full_cost(trainer.X_unpaired, trainer.Y_unpaired, prior).cpu()
            if not torch.isfinite(cost).all():
                raise RuntimeError(f"Non-finite cost for {pct}% condition")
            for tau in args.taus:
                direction, query, reference, tau_x, tau_y = "atac_to_rna", 0, 1, 1, tau
                print(f"\n=== {pct}% RNA retained, {direction}, tau={tau} ===", flush=True)
                trainer.logs = {}
                start = time.perf_counter()
                trainer.predict(model, tau_x=tau_x, tau_y=tau_y,
                                max_iter_sink=args.max_iter_sink, log_n_steps=log_n_steps)
                elapsed = time.perf_counter() - start
                plan = model.get_plan(cost, trainer.test_f.cpu(), trainer.test_g.cpu(),
                                      n_x=len(idx), n_y=len(y_base))
                query_plan = plan.T if query == 1 else plan
                query_mass = query_plan.sum(1)
                if not torch.isfinite(plan).all() or (query_mass <= 0).any():
                    raise RuntimeError(f"Invalid plan for {pct}%, {direction}, tau={tau}")
                predictions = transport_annotations(
                    query_plan.numpy(), split_labels[reference], False, "cpu")
                eligible = np.isin(split_labels[query], split_labels[reference])
                acc, balanced_acc = get_acc(predictions[eligible], split_labels[query][eligible])
                all_acc, all_balanced_acc = get_acc(predictions, split_labels[query])
                error = float(trainer.logs["test_err_x"][-1])
                rows.append(dict(
                    cell_type=args.cell_type, retained_pct=pct, tau=tau,
                    direction=direction, query_modality=modalities[query],
                    reference_modality=modalities[reference], tau_x=tau_x, tau_y=tau_y,
                    epsilon=float(model.epsilon), accuracy=float(acc),
                    balanced_accuracy=float(balanced_acc), accuracy_all_queries=float(all_acc),
                    balanced_accuracy_all_queries=float(all_balanced_acc),
                    n_rna=len(idx), n_atac=len(y_base),
                    n_target_rna=int((split_labels[0] == args.cell_type).sum()),
                    n_target_atac=int((split_labels[1] == args.cell_type).sum()),
                    n_accuracy_queries=int(eligible.sum()),
                    n_accuracy_excluded=int((~eligible).sum()),
                    n_reference_cells=len(split_labels[reference]),
                    converged=bool(error < trainer.sink_tol), sinkhorn_checked_error=error,
                    sinkhorn_iterations=min(len(trainer.logs["test_err_x"]) * log_n_steps,
                                            args.max_iter_sink),
                    query_marginal_l1=float((query_mass - 1 / len(query_mass)).abs().sum()),
                    plan_mass=float(query_mass.sum()), prediction_seconds=elapsed,
                ))
                if not rows[-1]["converged"]:
                    print("WARNING: native prediction reached its iteration limit without convergence")
                # Save each completed direction so an interrupted job retains its results.
                pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
                del plan, query_plan, query_mass
            del cost
        table = pd.DataFrame(rows)
        (output / "completed.json").write_text(json.dumps({
            "completed_splits": len(retained), "completed_predictions": len(rows),
            "all_converged": bool(table.converged.all()),
        }, indent=2) + "\n")
    print(f"Finished: {output / 'metrics.csv'}", flush=True)
    if not table.converged.all():
        print("WARNING: some plans did not converge; inspect metrics.csv and run.log")


if __name__ == "__main__":
    main()
