"""Refresh the small W&B tables used by Quant_metrics_plots.ipynb.

Read-only Public API access using an existing W&B login; no training or run updates.
Run: python export_wandb_tables.py --output /tmp/benchmark_refresh
Only the four plotted W&B tables are exported; MOp/PBMC post-fit evaluations
are handled by export_local_tables.py. Plotting the shipped data needs no login.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import argparse

import numpy as np
import pandas as pd

PROJECT = "jsamaran-Institut Pasteur/semi-paired"
SEEDS = {822, 1356, 7503, 4027, 8459}
METHODS = ["CHAMPOLLION", "midas", "seurat", "scconfluence", "scmomat", "multivi"]
CITE_MULTIVI_GROUP = "cite_opp_final_bench_multivi_v0"
SPLIT_COUNTS = {
    "cite_opp": dict(zip(
        ["split_smallest", "split_0.05", "split_0.1", "split_0.2",
         "split_0.4", "split_0.7", "split_1.0"],
        [500, 2280, 4560, 9121, 18242, 31924, 45607])),
    "multi_opp": dict(zip(
        ["split_smallest", "split_0.05", "split_0.1", "split_0.2",
         "split_0.4", "split_0.7", "split_1.0"],
        [500, 1673, 3346, 6692, 13384, 23422, 33460])),
}
MIDAS_GROUPS = {
    "pbmc_all": "pbmc_all_final_bench_midas_v0",
    "cite_opp": "cite_opp_final_bench_midas_v1",
    "multi_opp": "multi_opp_final_bench_midas_v1",
}
LEGACY_GROUPS = [
    f"{dataset}_final_bench_{method}_v0"
    for dataset in ("pbmc_all", "cite_opp", "multi_opp")
    for method in ("us", "baselines", "seurat")
    if (dataset, method) != ("cite_opp", "seurat")
] + ["cite_opp_final_bench_seurat_v1"]
NEW_GROUPS = {
    **{group: (dataset, ["midas"]) for dataset, group in MIDAS_GROUPS.items()},
    **{f"{dataset}_final_bench_scconfluence_v0": (dataset, ["scconfluence"])
       for dataset in ("pbmc_all", "cite_opp", "multi_opp")},
    "pbmc_all_final_bench_multivi_scmomat_v1": ("pbmc_all", ["scmomat", "multivi"]),
    "multi_opp_final_bench_multivi_scmomat_v1": ("multi_opp", ["scmomat", "multivi"]),
    "cite_opp_final_bench_scmomat_v1": ("cite_opp", ["scmomat"]),
    CITE_MULTIVI_GROUP: ("cite_opp", ["multivi"]),
    "MOp_bench_baselines_v1": ("MOp", ["midas", "scconfluence", "scmomat", "multivi"]),
    "MOp_bench_seurat_v0": ("MOp", ["seurat"]),
}
EMBEDDING_GROUP = "cite_opp_input_embedding_grid_v0"
GRID_GROUP = "cite_opp_lambda_grid_v2"
EXPERIMENT_GROUPS = [EMBEDDING_GROUP, GRID_GROUP]
REFERENCE_GROUPS = {
    f"{dataset}_final_bench_scconfluence_v0"
    for dataset in ("cite_opp", "multi_opp")
}
GROUPS = sorted(set(LEGACY_GROUPS) | set(NEW_GROUPS) | set(EXPERIMENT_GROUPS))
FILTERS = {"$or": [
    {"group": {"$in": [group for group in GROUPS if group not in REFERENCE_GROUPS]}},
    *[{"group": group, "config.split_name": "split_smallest"}
      for group in sorted(REFERENCE_GROUPS)],
]}


def metric(summary, name):
    """Prefer current annotated keys, retaining the exact key for provenance."""
    keys = [f"{name}_celltype", name] if "acc" in name else [name]
    for key in keys:
        value = summary.get(key)
        if isinstance(value, (float, int)) and np.isfinite(value) and 0 <= value <= 1:
            return float(value), key
    raise ValueError(f"Missing finite [0, 1] metric: {keys}")


def record(run):
    c, s = run.config, run.summary_metrics
    dataset = c["dataset"]
    method = str(c.get("baseline_name") or "CHAMPOLLION")
    method = method.lower() if method != "CHAMPOLLION" else method
    gamma = float(c["iOT.problem.gamma"]) if method == "CHAMPOLLION" else np.nan
    if method == "CHAMPOLLION":
        lta, source = metric(s, "test_acc")
    elif method == "seurat":
        xy, xy_source = metric(s, "test_x2y_acc")
        yx, yx_source = metric(s, "test_y2x_knn_acc")
        lta, source = (xy + yx) / 2, f"mean({xy_source}, {yx_source})"
    else:
        lta, source = metric(s, "test_knn_acc")
    fosc = metric(s, "test_foscttm")[0] if dataset != "MOp" else np.nan
    split = c["split_name"]
    return {
        "dataset": dataset, "split_name": split, "method": method,
        "seed": c["seed"], "gamma": gamma, "LTA": lta, "FOSCTTM": fosc,
        "n_paired": SPLIT_COUNTS.get(dataset, {}).get(split, np.nan),
        "run_id": run.id, "run_url": run.url, "group": run.group,
        "lta_source": source,
    }


def experiment_record(run):
    row = record(run)
    c, s = run.config, run.summary_metrics
    for name, value in (("acc_celltype", row["LTA"]), ("foscttm", row["FOSCTTM"])):
        xy = float(s[f"test_x2y_{name}"])
        yx = float(s[f"test_y2x_{name}"])
        if not all(np.isfinite(v) and 0 <= v <= 1 for v in (xy, yx)):
            raise ValueError(f"Invalid directional metric: {run.id}, {name}")
        np.testing.assert_allclose(value, (xy + yx) / 2, atol=1e-12, rtol=0)
    return {
        **row, "lambda": c["iOT.problem.lamb"],
        "rna_input": c["input_choice.rna.entry"],
        "other_input": c["input_choice.adt.entry"],
    }


def validate_experiment(table, runs, group):
    """Require the exact current single-seed designs; never fill missing cells."""
    splits = {"split_smallest", "split_1.0"}
    shared = {"dataset": "cite_opp", "seed": 822, "test_mode": False,
              "iOT.problem.epsilon": 1, "iOT.problem.tau": 1,
              "iOT.predict.tau": 1, "iOT.problem.regularization": "lasso",
              "input_choice.use_prior": True}
    for run in runs:
        if any(run.config.get(k) != v for k, v in shared.items()):
            raise ValueError(f"Fixed settings changed: {group}, {run.id}")
    if group == GRID_GROUP:
        expected = {(s, l, g) for s in splits for l in [0, 10, 20, 50, 100]
                    for g in [.001, .01, .1, 1]}
        keys = ["split_name", "lambda", "gamma"]
        allowed_varying = {"split_name", "iOT.problem.lamb", "iOT.problem.gamma"}
        if not (table.rna_input.eq("pca") & table.other_input.eq("norm")).all():
            raise ValueError("The lambda/gamma grid must use RNA PCA / CLR ADT (norm).")
    else:
        expected = {(s, r, a) for s in splits
                    for r, a in [("pca", "pca"), ("harmony", "harmony"),
                                 ("X_scVI_32", "harmony")]}
        keys = ["split_name", "rna_input", "other_input"]
        allowed_varying = {"split_name", "input_choice.rna.entry", "input_choice.adt.entry"}
        if not (table["lambda"].eq(20) & table.gamma.eq(.01)).all():
            raise ValueError("The embedding comparison must use lambda=20, gamma=.01.")
    actual = set(table[keys].itertuples(index=False, name=None))
    if actual != expected or len(table) != len(expected):
        raise ValueError(f"Incomplete or duplicate experiment grid: {group}")
    config_keys = set().union(*(r.config.keys() for r in runs))
    if any(set(r.config) != config_keys for r in runs):
        raise ValueError(f"Inconsistent config keys: {group}")
    varying = {k for k in config_keys
               if len({json.dumps(r.config[k], sort_keys=True) for r in runs}) > 1}
    if varying != allowed_varying:
        raise ValueError(f"Unexpected changing settings in {group}: {varying}")


def validate_cite_multivi(table, runs):
    """Require all seven splits and five seeds before refreshing the CITE curve."""
    selected = table.loc[table.group.eq(CITE_MULTIVI_GROUP)]
    expected = {(split, seed) for split in SPLIT_COUNTS["cite_opp"] for seed in SEEDS}
    actual = set(selected[["split_name", "seed"]].itertuples(index=False, name=None))
    if actual != expected or len(selected) != len(expected) or len(runs) != len(expected):
        raise ValueError("CITE MultiVI must contain exactly seven splits x five seeds.")
    for run in runs:
        for name in ("knn_acc_celltype", "foscttm"):
            summary = run.summary_metrics
            xy, yx = (metric(summary, f"test_{direction}_{name}")[0]
                      for direction in ("x2y", "y2x"))
            np.testing.assert_allclose(summary[f"test_{name}"], (xy + yx) / 2,
                                       atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination for the four CSVs and their export manifest")
    args = parser.parse_args()
    project, out = args.project, args.output.resolve()
    import wandb
    print(f"Reading {len(GROUPS)} selected groups from {project}...", flush=True)
    api = wandb.Api(timeout=60)
    runs = list(api.runs(project, filters=FILTERS, per_page=100, lazy=False))
    print(f"Read {len(runs)} runs from {len(GROUPS)} selected W&B groups.", flush=True)
    rows, gamma_rows, skipped, provenance = [], [], [], []
    experiment_rows = {group: [] for group in EXPERIMENT_GROUPS}
    experiment_runs = {group: [] for group in EXPERIMENT_GROUPS}
    excluded = Counter()
    for run in runs:
        c = run.config
        ds = c.get("dataset")
        method = str(c.get("baseline_name") or "CHAMPOLLION")
        method = method.lower() if method != "CHAMPOLLION" else method
        if ds == "MOp" and method == "seurat" and run.group != "MOp_bench_seurat_v0":
            excluded["superseded MOp Seurat runs"] += 1
            continue
        if run.group in LEGACY_GROUPS:
            if method not in {"CHAMPOLLION", "seurat"}:
                excluded["superseded legacy baseline"] += 1
                continue
            if method == "CHAMPOLLION" and ds != "cite_opp":
                if not np.isclose(float(c["iOT.problem.gamma"]), .01, rtol=0, atol=1e-12):
                    excluded["non-main gamma outside Cite supplementary"] += 1
                    continue
        elif run.group in NEW_GROUPS:
            expected_ds, allowed_methods = NEW_GROUPS[run.group]
            if ds != expected_ds or method not in allowed_methods:
                raise ValueError(f"Dataset/method mismatch in {run.group}: {run.id}")
        if ds == "MOp" and c.get("split_name") != "batch_145_hvg":
            raise ValueError(f"Unexpected MOp split: {run.id}")
        try:
            if run.state != "finished":
                raise ValueError(f"Run state is {run.state}, not finished")
            row = experiment_record(run) if run.group in EXPERIMENT_GROUPS else record(run)
        except (KeyError, TypeError, ValueError) as exc:
            skipped.append({"run_id": run.id, "group": run.group, "dataset": ds,
                            "split_name": c.get("split_name"), "method": method,
                            "seed": c.get("seed"), "gamma": c.get("iOT.problem.gamma"),
                            "state": run.state, "reason": str(exc)})
            continue
        if run.group in EXPERIMENT_GROUPS:
            experiment_rows[run.group].append(row)
            experiment_runs[run.group].append(run)
        else:
            if method == "CHAMPOLLION" and ds == "cite_opp":
                gamma_rows.append(row)
            if method != "CHAMPOLLION" or np.isclose(row["gamma"], .01, rtol=0, atol=1e-12):
                rows.append(row)
        provenance.append({"id": run.id, "url": run.url, "group": run.group,
                           "created_at": run.created_at})
    tables = {"benchmark": pd.DataFrame(rows), "cite_gamma": pd.DataFrame(gamma_rows)}
    tables.update({
        "cite_embeddings": pd.DataFrame(experiment_rows[EMBEDDING_GROUP]),
        "cite_lambda_gamma": pd.DataFrame(experiment_rows[GRID_GROUP]),
    })
    for name, table in tables.items():
        if table.empty:
            raise ValueError(f"No results for {name}")
        keys = (["dataset", "split_name", "method", "seed", "gamma"]
                if name in {"benchmark", "cite_gamma"}
                else ["split_name", "seed", "lambda", "gamma", "rna_input", "other_input"])
        if table.duplicated(keys).any() or table.run_id.duplicated().any():
            raise ValueError(f"Duplicate run/seed combinations in {name}")
        table.sort_values(keys, inplace=True, na_position="last")
    validate_experiment(tables["cite_embeddings"], experiment_runs[EMBEDDING_GROUP], EMBEDDING_GROUP)
    validate_experiment(tables["cite_lambda_gamma"], experiment_runs[GRID_GROUP], GRID_GROUP)
    validate_cite_multivi(tables["benchmark"],
                         [run for run in runs if run.group == CITE_MULTIVI_GROUP])

    manifest = {
        "project": project, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_groups": GROUPS, "api_filters": FILTERS,
        "metric_definitions": {
            "CHAMPOLLION LTA": "test_acc_celltype, otherwise historical test_acc; plan-mass label transfer",
            "Seurat LTA": "mean(test_x2y_acc, test_y2x_knn_acc), preferring _celltype keys",
            "Embedding baseline LTA": "test_knn_acc_celltype, otherwise test_knn_acc",
            "FOSCTTM": "test_foscttm; naturally unpaired MOp has no FOSCTTM",
            "Directions": "All reported main metrics average the two transfer directions",
        },
        "main_gamma": .01, "mop_champollion": "Added separately from local relaxed-OT results",
        "scconfluence_OP": "Only split_smallest; plotted as a horizontal median reference",
        "split_counts_source": "Original OP prepared-split paired_mask sums",
        "split_counts": SPLIT_COUNTS, "table_rows": {k: len(v) for k, v in tables.items()},
        "intentionally_excluded_counts": dict(excluded),
        "skipped_runs": skipped, "selected_run_provenance": provenance,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        temp = out / f"{name}.csv.tmp"
        table.to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")
    temp = out / "wandb_export.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temp.replace(out / "wandb_export.json")
    print(json.dumps(manifest["table_rows"], indent=2), flush=True)
    print(f"Skipped {len(skipped)} incomplete/invalid runs; details in wandb_export.json.")
    print(tables["benchmark"].groupby(["dataset", "method"]).size().to_string())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
