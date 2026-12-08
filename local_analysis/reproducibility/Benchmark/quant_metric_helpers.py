"""Small plotting routines for Quant_metrics_plots.ipynb.

Inputs are scalar result tables. No W&B calls, model imports, fitting, or OT solves.
Aggregation matches the source notebooks: bars median ± sample SD; split curves
median/IQR; gamma curves median; ablations and stress tests are single-seed results.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns

METHODS = ["CHAMPOLLION", "midas", "seurat", "scconfluence", "scmomat", "multivi"]
NAMES = dict(zip(METHODS, ["CHAMPOLLION", "MIDAS", "Seurat", "scConfluence", "scMoMaT", "MultiVI"]))
COLORS = dict(zip(METHODS, np.array(sns.color_palette("Set2", 8))[[5, 7, 3, 0, 2, 1]]))
MARKERS = dict(zip(METHODS, ["o", "^", "s", "D", "v", "P"]))
METRIC_LABELS = {"LTA": "LTA ↑", "FOSCTTM": "FOSCTTM ↓"}
EXTREME_SPLITS = ["split_smallest", "split_1.0"]
EXTREME_LABELS = ["Very small bridge", "Large bridge"]


def set_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 100, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
        # The paper panels used 0.5 pt grid lines in the original notebook kernel.
        "grid.linewidth": .5,
    })


def load_tables(folder):
    """Read only small CSVs, with explicit score and uniqueness checks."""
    folder = Path(folder)
    names = ["benchmark", "cite_gamma", "cite_embeddings", "cite_lambda_gamma",
             "pbmc_stress", "mop_relaxed", "mop_ablation"]
    # Preserve original binary floats, including four-decimal annotation ties.
    tables = {name: pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")
              for name in names}
    for name, data in tables.items():
        if data.empty:
            raise ValueError(f"Empty table: {name}")
        for metric in ["LTA", "FOSCTTM", "accuracy", "mean_accuracy"]:
            if metric in data:
                values = data[metric].dropna()
                if not (np.isfinite(values).all() and values.between(0, 1).all()):
                    raise ValueError(f"Invalid {metric} in {name}")
    benchmark = pd.concat([tables["benchmark"], tables["mop_relaxed"]], ignore_index=True)
    keys = ["dataset", "split_name", "method", "seed"]
    if benchmark.duplicated(keys).any():
        raise ValueError("Duplicate benchmark seed results.")
    champ = benchmark.loc[benchmark.method.eq("CHAMPOLLION")]
    assert np.allclose(champ.gamma, .01)
    assert benchmark.LTA.notna().all()
    assert benchmark.loc[~benchmark.dataset.eq("MOp"), "FOSCTTM"].notna().all()
    tables["benchmark"] = benchmark
    return tables


def save_figure(fig, folder, name):
    """Save vector PDF/SVG plus a PNG; the notebook keeps a smaller inline image."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=250, bbox_inches="tight")


def _axis_fonts(axes, xlabel_fontsize, ylabel_fontsize, tick_fontsize):
    """Apply independently adjustable axis-label and tick sizes."""
    for ax in np.asarray(axes, dtype=object).ravel():
        ax.xaxis.label.set_fontsize(xlabel_fontsize)
        ax.yaxis.label.set_fontsize(ylabel_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)


def method_bars(data, title, metrics=("LTA", "FOSCTTM"), *, figsize=None,
                title_fontsize=10, xlabel_fontsize=9, ylabel_fontsize=9, tick_fontsize=8):
    """Reproduce median ± sample SD and seed dots; singleton has no SD."""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(metrics), 1, figsize=figsize or (8, 3.0 * len(metrics)),
                             sharex=True, squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        for x, method in enumerate(METHODS):
            values = data.loc[data.method.eq(method), metric].dropna().to_numpy()
            if not len(values):
                ax.text(x, .03, "No completed\nruns", ha="center",
                        transform=ax.get_xaxis_transform(), fontsize=7)
                continue
            ax.bar(x, np.median(values), width=.7, color=COLORS[method],
                   edgecolor="black", linewidth=.7)
            if len(values) > 1:
                ax.errorbar(x, np.median(values), yerr=np.std(values, ddof=1),
                            fmt="none", color="black", capsize=4, linewidth=1.4)
            ax.scatter(x + rng.uniform(-.12, .12, len(values)), values,
                       s=20, color="black", alpha=.6, zorder=3, linewidths=0)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xticks(range(len(METHODS)), [NAMES[m] for m in METHODS])
    axes[0, 0].set_title(title, loc="left", fontweight="bold", pad=12, fontsize=title_fontsize)
    _axis_fonts(axes, xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    fig.tight_layout()
    return fig


def split_curves(data, title, *, figsize=(7.8, 6), title_fontsize=10,
                 xlabel_fontsize=9, ylabel_fontsize=9, tick_fontsize=8, legend_fontsize=9):
    """Actual bridge sizes; median/IQR; scConfluence is one horizontal reference."""
    split_counts = data[["split_name", "n_paired"]].drop_duplicates().sort_values("n_paired")
    assert not split_counts.split_name.duplicated().any()
    splits, x = split_counts.split_name.tolist(), split_counts.n_paired.to_numpy()
    methods = [method for method in METHODS if method in set(data.method)]
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    rng = np.random.default_rng(42)
    for ax, metric in zip(axes, ["LTA", "FOSCTTM"]):
        for method in methods:
            part = data.loc[data.method.eq(method)]
            if method == "scconfluence":
                assert set(part.split_name) == {"split_smallest"}
                ax.axhline(part[metric].median(), color=COLORS[method], linestyle="--",
                           linewidth=1.8, label=NAMES[method])
                continue
            grouped = part.groupby("split_name")[metric]
            med = grouped.median().reindex(splits).to_numpy()
            low = grouped.quantile(.25).reindex(splits).to_numpy()
            high = grouped.quantile(.75).reindex(splits).to_numpy()
            ax.plot(x, med, color=COLORS[method], marker=MARKERS[method],
                    markersize=5, linewidth=1.6, label=NAMES[method])
            ax.fill_between(x, low, high, color=COLORS[method], alpha=.25)
            ax.scatter(part.n_paired + rng.uniform(-.12, .12, len(part)), part[metric],
                       color=COLORS[method], marker=MARKERS[method], s=13, alpha=.5,
                       linewidths=0, zorder=3)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(axis="y", alpha=.15)
    axes[0].set_title(title, loc="left", fontweight="bold", pad=12, fontsize=title_fontsize)
    axes[-1].set_xlabel("Number of paired cells")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(.80, .5),
               frameon=False, fontsize=legend_fontsize)
    _axis_fonts(axes, xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    fig.tight_layout(rect=(0, 0, .81, 1))
    return fig


def pbmc_stress(data, taus=(.8, .9, .95, .99, 1.), *, figsize=(6.7, 4.3),
                title_fontsize=10, xlabel_fontsize=9, ylabel_fontsize=9,
                tick_fontsize=8, legend_fontsize=8):
    """ATAC labels → RNA queries; same values as the original composition sweep."""
    selected = data.loc[data.tau.isin(taus)].copy()
    assert set(selected.direction) == {"atac_to_rna"}
    assert len(selected) == 5 * len(taus) and not selected.duplicated(["retained_pct", "tau"]).any()
    relaxed = [tau for tau in taus if tau != 1]
    colors = dict(zip(relaxed, plt.colormaps["viridis"](np.linspace(.90, .04, len(relaxed)))))
    fig, ax = plt.subplots(figsize=figsize)
    for tau in taus:
        curve = selected.loc[selected.tau.eq(tau)].sort_values("retained_pct")
        ax.plot(curve.retained_pct, curve.accuracy, marker="o", markersize=4,
                color="#202020" if tau == 1 else colors[tau],
                linestyle=(0, (4, 2)) if tau == 1 else "-", linewidth=2 if tau == 1 else 1.6,
                label=rf"$\tau = {tau:g}$" + (" (balanced)" if tau == 1 else ""))
    ax.set(title="Unbalanced PBMC", xlabel="Classical monocytes retained in RNA",
           ylabel=METRIC_LABELS["LTA"], xticks=[0, 25, 50, 75, 100],
           xticklabels=["0%", "25%", "50%", "75%", "100%"], xlim=(-4, 104), ylim=(0, 1.025))
    ax.grid(axis="y", alpha=.22)
    ax.title.set_fontsize(title_fontsize)
    ax.legend(frameon=False, fontsize=legend_fontsize, loc="lower right",
              handlelength=4, numpoints=1)
    _axis_fonts([ax], xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    fig.tight_layout()
    return fig


def cite_gamma(data, *, figsize=(6.6, 5.6), title_fontsize=10,
               xlabel_fontsize=9, ylabel_fontsize=9, tick_fontsize=8):
    """Original all-split gamma panel: medians, discrete gamma spacing, log colorbar."""
    splits = data[["split_name", "n_paired"]].drop_duplicates().sort_values("n_paired")
    gammas = sorted(data.gamma.unique())
    norm = LogNorm(splits.n_paired.min(), splits.n_paired.max())
    cmap = plt.get_cmap("flare")
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, metric in zip(axes, ["LTA", "FOSCTTM"]):
        for row in splits.itertuples():
            med = (data.loc[data.split_name.eq(row.split_name)]
                   .groupby("gamma")[metric].median().reindex(gammas))
            ax.plot(range(len(gammas)), med, marker="o", linewidth=1.7, markersize=4,
                    color=cmap(norm(row.n_paired)))
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(axis="y", linestyle=":", alpha=.4)
    axes[0].set_title("OP Cite", loc="left",
                      pad=12, fontsize=title_fontsize)
    axes[-1].set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    axes[-1].set_xlabel(r"$\gamma$")
    fig.subplots_adjust(left=.13, right=.77, bottom=.12, top=.92, hspace=.22)
    cax = fig.add_axes([.82, .17, .025, .65])
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label="Number of paired cells")
    _axis_fonts([*axes, cax], xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    return fig


def cite_embeddings(data, *, figsize=(7, 5.8), xlabel_fontsize=9, ylabel_fontsize=9,
                    tick_fontsize=8, legend_fontsize=9, annotation_fontsize=7):
    """Grouped bars for both extreme splits, with vertically stacked metrics."""
    pairs = [("pca", "pca"), ("harmony", "harmony"), ("X_scVI_32", "harmony")]
    labels = [r"$\dfrac{\mathrm{PCA}}{\mathrm{PCA}}$",
              r"$\dfrac{\mathrm{Harmony}}{\mathrm{Harmony}}$",
              r"$\dfrac{\mathrm{scVI}}{\mathrm{Harmony}}$"]
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, metric in zip(axes, ["LTA", "FOSCTTM"]):
        for split, name, color, offset in zip(
                EXTREME_SPLITS, EXTREME_LABELS, ["#0072B2", "#D55E00"], [-.18, .18]):
            part = data.loc[data.split_name.eq(split)].set_index(["rna_input", "other_input"])
            assert set(part.index) == set(pairs) and len(part) == 3
            y = part.reindex(pairs)[metric].to_numpy()
            x = np.arange(3) + offset
            bars = ax.bar(x, y, width=.34, color=color, edgecolor="black", linewidth=.6, label=name)
            ax.bar_label(bars, labels=[f"{v:.3f}" if metric == "LTA" else f"{v:.4f}" for v in y],
                         padding=4, fontsize=annotation_fontsize)
        ax.set(ylabel=METRIC_LABELS[metric], xticks=range(3), xticklabels=labels,
               xlim=(-.6, 2.6))
        ax.set_ylim(0, 1 if metric == "LTA" else data[metric].max() * 1.25)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel(r"Input representation: $\dfrac{\mathrm{RNA}}{\mathrm{ADT}}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=legend_fontsize)
    _axis_fonts(axes, xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    fig.tight_layout(rect=(0, 0, 1, .94))
    return fig


def cite_heatmaps(data, *, figsize=(7.5, 5.5), title_fontsize=10,
                  xlabel_fontsize=9, ylabel_fontsize=9, tick_fontsize=8, annotation_fontsize=7.5):
    """The joint grid shown previously; shared scales and no interpolated cells."""
    lambdas, gammas = [0, 10, 20, 50, 100], [.001, .01, .1, 1.]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, .045], left=.08, right=.88,
                         bottom=.11, top=.92, wspace=.24, hspace=.30)
    for row, (metric, cmap_name, fmt) in enumerate([
            ("LTA", "viridis", ".3f"), ("FOSCTTM", "viridis_r", ".3f")]):
        norm = Normalize(data[metric].min(), data[metric].max())
        cmap = plt.get_cmap(cmap_name)
        for col, split in enumerate(EXTREME_SPLITS):
            ax = fig.add_subplot(gs[row, col])
            values = (data.loc[data.split_name.eq(split)]
                      .pivot(index="gamma", columns="lambda", values=metric)
                      .reindex(index=gammas, columns=lambdas).to_numpy())
            assert np.isfinite(values).all()
            im = ax.pcolormesh(np.arange(6) - .5, np.arange(5) - .5, values,
                               cmap=cmap, norm=norm, shading="flat", edgecolors="white", linewidth=.8)
            ax.set(xticks=range(5), xticklabels=lambdas, yticks=range(4),
                   yticklabels=[f"{g:g}" for g in gammas], xlabel=r"Prior weight $\lambda$")
            if col == 0:
                ax.set_ylabel(r"Lasso strength $\gamma$")
            ax.tick_params(which="both", length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for (i, j), value in np.ndenumerate(values):
                rgb = np.array(cmap(norm(value))[:3])
                rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                color = "black" if rgb @ [.2126, .7152, .0722] > .179 else "white"
                ax.text(j, i, format(value, fmt), ha="center", va="center",
                        fontsize=annotation_fontsize, color=color)
            if row == 0:
                ax.set_title(EXTREME_LABELS[col], fontsize=title_fontsize,
                             fontweight="bold", pad=12)
            _axis_fonts([ax], xlabel_fontsize, ylabel_fontsize, tick_fontsize)
        colorbar = fig.colorbar(im, cax=fig.add_subplot(gs[row, 2]))
        colorbar.outline.set_visible(False)
        colorbar.set_label(METRIC_LABELS[metric], fontsize=ylabel_fontsize)
        colorbar.ax.tick_params(labelsize=tick_fontsize)
    return fig


def mop_ablation(data, *, figsize=(7.8, 3.8), title_fontsize=10,
                 xlabel_fontsize=9, ylabel_fontsize=9, tick_fontsize=8, annotation_fontsize=9):
    """One seed, with directions averaged before drawing the ablation bars."""
    order = ["Full configuration", "Balanced transport", "PCA instead of Harmony", "Without prior",
             "γ = 1", "No sparse regularization"]
    rows = data.set_index("condition").loc[order]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(range(len(order)), rows.mean_accuracy, width=.62, color="#0072B2")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in rows.mean_accuracy],
                 padding=4, fontsize=annotation_fontsize)
    ax.set(xticks=range(len(order)), xticklabels=["CHAMPOLLION", "Balanced\ntransport",
                                     "PCA", "Without prior", r"$\gamma = 1$",
                                     r"$\gamma = 0$"],
           ylabel=METRIC_LABELS["LTA"], ylim=(0, 1.02), title="MOp ablation study")
    ax.title.set_fontsize(title_fontsize)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=8)
    _axis_fonts([ax], xlabel_fontsize, ylabel_fontsize, tick_fontsize)
    fig.tight_layout()
    return fig
