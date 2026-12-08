"""Export the plotted PBMC and mouse-cortex scores from saved evaluations.

No datasets, fitted models or plans are loaded. See Quant_metrics_plots.ipynb
for the fitting/evaluation commands. Each input is optional so a single panel
can be refreshed independently. Use a separate --output to compare new results
with the paper snapshot before replacing plot_data/*.csv.

The MOp ablation reader also accepts the original bench_us_v0 archive layout
(variant/split/seed_822/semi_relaxed_tau_grid/tau_*/metrics.csv).
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


SEEDS = [822, 1356, 4027, 7503, 8459]
DIRECTIONS = ["rna_to_atac", "atac_to_rna"]
ABLATIONS = [
    ("full", "Full configuration", "harmony", True, .01, .5),
    ("balanced", "Balanced transport", "harmony", True, .01, 1.),
    ("pca", "PCA instead of Harmony", "pca", True, .01, .5),
    ("no_prior", "Without prior", "harmony", False, .01, .5),
    ("gamma1", "γ = 1", "harmony", True, 1., .5),
    ("gamma0", "No sparse regularization", "harmony", True, 0., .5),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_name(path):
    path = path.resolve()
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(path)


def read(path, sources):
    sources[source_name(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".csv":
        return pd.read_csv(path, float_precision="round_trip")
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return yaml.safe_load(path.read_text())


def valid_accuracy(values):
    require(np.isfinite(values).all() and values.between(0, 1).all(), "Invalid LTA")


def mop_scores(folder, tau, seeds, sources):
    """Validate directional predictions, then average directions within a seed."""
    current = (folder / "directional_lta.csv").exists()
    source = folder / ("directional_lta.csv" if current else "metrics.csv")
    frame = read(source, sources)
    saved = read(folder / ("manifest.json" if current else "settings.json"), sources)
    completed = read(folder / "completed.json", sources)
    require(saved["refit"] is False and completed["all_converged"] is True,
            f"Incomplete or refitted MOp evaluation: {folder}")
    rows = frame.loc[frame.tau.eq(tau)].copy()
    rows["seed"] = rows.seed.astype(str).str.removeprefix("seed_").astype(int)
    actual = set(rows[["seed", "direction"]].itertuples(index=False, name=None))
    expected = {(seed, direction) for seed in seeds for direction in DIRECTIONS}
    require(actual == expected and len(rows) == len(expected), f"Incomplete/duplicate MOp scores: {folder}")
    valid_accuracy(rows.accuracy)
    require(rows.converged.eq(True).all()
            and (rows.sinkhorn_checked_error < saved["sink_tol"]).all(),
            f"Unconverged MOp prediction: {folder}")
    for direction, tx, ty in [("rna_to_atac", tau, 1.), ("atac_to_rna", 1., tau)]:
        part = rows.loc[rows.direction.eq(direction)]
        require(part.tau_x.eq(tx).all() and part.tau_y.eq(ty).all(), "Incorrect MOp marginals")
    per_seed = rows.pivot(index="seed", columns="direction", values="accuracy").sort_index()
    per_seed["LTA"] = per_seed[DIRECTIONS].mean(axis=1)
    if current:
        source = folder / "per_seed_lta.csv"
        recorded = read(source, sources).loc[lambda d: d.tau.eq(tau)].set_index("seed").sort_index()
        require(list(recorded.index) == list(per_seed.index), "MOp per-seed/directional seed mismatch")
        np.testing.assert_allclose(recorded[DIRECTIONS + ["LTA"]], per_seed[DIRECTIONS + ["LTA"]],
                                   rtol=0, atol=1e-12)
        # Retain the saved binary values, including the rounding of the original aggregation.
        per_seed = recorded[DIRECTIONS + ["LTA"]]
    return per_seed, source, saved


def mop_main(folder, sources):
    fitted_path = folder / "fitted_run_config.yml"
    fitted = (read(fitted_path, sources) if fitted_path.exists()
              else read(folder.parent / "run_cfgs.yml", sources)["iot-"])
    p = fitted["iOT"]["problem"]
    require(all(fitted["input_choice"][mod]["entry"] == "harmony" for mod in ["rna", "atac"])
            and fitted["input_choice"]["use_prior"] is True
            and p["gamma"] == .01 and p["lamb"] == 20 and p["epsilon"] == 1 and p["tau"] == 1
            and fitted["iOT"]["train"]["gradient_norm_tol"] is None,
            "Unexpected fitted MOp main-benchmark configuration")
    scores, source, _ = mop_scores(folder, .5, SEEDS, sources)
    return pd.DataFrame([
        dict(dataset="MOp", split_name="batch_145_hvg", method="CHAMPOLLION",
             seed=seed, gamma=.01, tau=.5, LTA=row.LTA, source_file=source_name(source))
        for seed, row in scores.iterrows()
    ])


def mop_ablation(folder, sources):
    records, full_config, full_matrix = [], None, None
    for name, condition, entry, prior, gamma, tau in ABLATIONS:
        path = folder / name
        if not path.is_dir():
            variant = f"iot-{entry}_gamma[{gamma}]_gradient_norm_tol[None]_use_prior[{prior}]"
            path = folder / variant / "batch_145_hvg/seed_822/semi_relaxed_tau_grid" / f"tau_{tau:g}"
        fitted = read(path / "fitted_run_config.yml", sources)
        if full_config is None:
            full_config = deepcopy(fitted)
            p = fitted["iOT"]["problem"]
            require(p["lamb"] == 20 and p["epsilon"] == 1 and p["tau"] == 1
                    and fitted["iOT"]["train"]["gradient_norm_tol"] is None,
                    "Unexpected full MOp fitted configuration")
        expected = deepcopy(full_config)
        for modality in ["rna", "atac"]:
            expected["input_choice"][modality]["entry"] = entry
        expected["input_choice"]["use_prior"] = prior
        expected["iOT"]["problem"]["gamma"] = gamma
        require(fitted == expected, f"Unexpected fitted ablation settings: {condition}")
        scores, source, saved = mop_scores(path, tau, [822], sources)
        matrix = saved["A_sha256"]
        if isinstance(matrix, dict):
            matrix = matrix["822"]
        if name == "full":
            full_matrix = matrix
        if name == "balanced":
            require(matrix == full_matrix, "Balanced transport must reuse the full configuration's fitted A")
        records.append(dict(condition=condition, tau=tau, gamma=gamma,
                            mean_accuracy=float(scores.loc[822, "LTA"]), source_file=source_name(source)))
    return pd.DataFrame(records)


def pbmc(folder, sources):
    source = folder / "metrics.csv"
    frame = read(source, sources)
    saved = read(folder / "settings.json", sources)
    fitted = read(folder / "run_config.yml", sources)
    completed = read(folder / "completed.json", sources)
    require(saved["retained_percentages"] == [0, 25, 50, 75, 100]
            and saved["subsample_seed"] == 822 and saved["cell_type"] == "classical monocytes"
            and saved["query_tau"] == 1 and saved["epsilon"] == 1,
            "Unexpected PBMC composition experiment")
    require(fitted["iOT"]["problem"]["gamma"] == .01 and fitted["input_choice"]["use_prior"] is True,
            "Unexpected PBMC fitted configuration")
    require(completed["completed_predictions"] == len(frame), "Incomplete PBMC sweep")
    rows = frame.loc[frame.direction.eq("atac_to_rna") & frame.tau.isin([.8, .9, .95, .99, 1.])].copy()
    expected = {(pct, tau) for pct in [0, 25, 50, 75, 100] for tau in [.8, .9, .95, .99, 1.]}
    require(len(rows) == 25 and set(rows[["retained_pct", "tau"]].itertuples(index=False, name=None)) == expected,
            "Incomplete/duplicate plotted PBMC conditions")
    require(rows.tau_x.eq(1).all() and np.array_equal(rows.tau_y, rows.tau), "Incorrect PBMC marginals")
    valid_accuracy(rows.accuracy)
    require(np.array_equal(rows.converged, rows.sinkhorn_checked_error < saved["sink_tol"]),
            "PBMC convergence flags disagree with the stopping check")
    rows["seed"], rows["gamma"], rows["source_file"] = 822, .01, source_name(source)
    return rows[["retained_pct", "tau", "direction", "accuracy", "seed", "gamma", "converged",
                 "sinkhorn_checked_error", "source_file"]].sort_values(["tau", "retained_pct"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbmc", type=Path, help="pbmc_tau_grid.py output directory")
    parser.add_argument("--mop-main", type=Path, help="Five-seed evaluate_mop_lta.py output directory")
    parser.add_argument("--mop-ablations", type=Path, help="Parent of the six ablation evaluation folders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not any([args.pbmc, args.mop_main, args.mop_ablations]):
        parser.error("Choose at least one input evaluation directory")
    sources, tables = {}, {}
    for path, name, loader in [(args.pbmc, "pbmc_stress", pbmc),
                               (args.mop_main, "mop_relaxed", mop_main),
                               (args.mop_ablations, "mop_ablation", mop_ablation)]:
        if path is not None:
            tables[name] = loader(path.resolve(), sources)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    manifest = {"exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": sources, "output_rows": {k: len(v) for k, v in tables.items()},
                "definitions": {"mop": "Equal-weight mean of directional LTA, then seed aggregation in the notebook.",
                                "pbmc": "ATAC-to-RNA LTA; retain the recorded convergence flags."}}
    (args.output / "local_export.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {manifest['output_rows']} to {args.output}")


if __name__ == "__main__":
    main()
