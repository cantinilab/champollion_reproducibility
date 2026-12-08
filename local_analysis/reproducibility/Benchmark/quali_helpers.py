"""Plot the PBMC transport plan and UMAPs without importing training code."""
from pathlib import Path
import warnings

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import seaborn as sns

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r"Importing read_.* from `anndata` is deprecated", category=FutureWarning)
    import scanpy as sc

CELLTYPE_ORDER = ["CD56$^+$ NK", "CD56$^-$ NK", "mem CD4", "naive CD8", "cMono"]
_colors = sns.color_palette("Set1", 10)
PALETTE = {
    "RNA": "#59C4FF", "ATAC": "#FF8C58",
    "CD56$^+$ NK": _colors[0], "CD56$^-$ NK": _colors[7],
    "mem CD4": _colors[2], "naive CD8": _colors[3], "cMono": _colors[6],
}


def load_plot_data(folder):
    """Load frozen plot inputs; no original dataset or UMAP computation is needed."""
    folder = Path(folder)
    with np.load(folder / "pbmc_plan.npz", allow_pickle=False) as saved:
        inputs = {key: saved[key] for key in
                  ["plan", "rna_labels", "atac_labels", "rna_ids", "atac_ids"]}
    shape = (len(inputs["rna_ids"]), len(inputs["atac_ids"]))
    if inputs["plan"].shape != shape or not np.isfinite(inputs["plan"]).all():
        raise ValueError("Saved plan does not match the cell identifiers.")

    with np.load(folder / "pbmc_umaps.npz", allow_pickle=False) as saved:
        obs = pd.DataFrame({key: saved[key] for key in ["modality", "celltype", "cell_id"]})
        obs.index = pd.Index(obs["modality"] + ":" + obs["cell_id"])
        expected_ids = np.concatenate([inputs["rna_ids"], inputs["atac_ids"]])
        expected_labels = np.concatenate([inputs["rna_labels"], inputs["atac_labels"]])
        expected_modalities = np.repeat(["RNA", "ATAC"], shape)
        if (not obs.index.is_unique
                or not np.array_equal(obs["cell_id"].to_numpy(), expected_ids)
                or not np.array_equal(obs["celltype"].to_numpy(), expected_labels)
                or not np.array_equal(obs["modality"].to_numpy(), expected_modalities)):
            raise ValueError("Saved UMAP annotations do not match the plan's cell order.")
        adatas = {}
        for method in saved["method_names"].tolist():
            coordinates = saved[f"umap_{method}"]
            if coordinates.shape != (len(obs), 2) or not np.isfinite(coordinates).all():
                raise ValueError(f"Invalid saved UMAP coordinates for {method}.")
            adata = ad.AnnData(X=np.empty((len(obs), 0), dtype=np.float32), obs=obs.copy())
            adata.obsm["X_umap"] = coordinates
            adatas[method] = adata
    return inputs, adatas


def make_adata(values, inputs):
    """Retain original RNA-then-ATAC ordering and input numeric precision."""
    n_rna, n_atac = len(inputs["rna_ids"]), len(inputs["atac_ids"])
    assert values.shape[0] == n_rna + n_atac and np.isfinite(values).all()
    obs = pd.DataFrame({
        "modality": ["RNA"] * n_rna + ["ATAC"] * n_atac,
        "celltype": np.concatenate([inputs["rna_labels"], inputs["atac_labels"]]),
        "cell_id": np.concatenate([inputs["rna_ids"], inputs["atac_ids"]]),
    }, index=[f"RNA:{x}" for x in inputs["rna_ids"]] + [f"ATAC:{x}" for x in inputs["atac_ids"]])
    return ad.AnnData(X=values, obs=obs)


def compute_umap(adata, *, n_neighbors=15, min_dist=.2, random_state=0):
    """The original Scanpy calls, now with their seed-0 defaults made explicit."""
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, random_state=random_state)
    sc.tl.umap(adata, min_dist=min_dist, random_state=random_state)
    assert np.isfinite(adata.obsm["X_umap"]).all()
    return adata


def plot_umap(adata, *, figsize=None, title_fontsize=12, xlabel_fontsize=10,
              ylabel_fontsize=10, legend_fontsize=10, alpha=.6, point_size=None):
    """Redraw existing in-memory coordinates; this function never computes UMAP."""
    axes = sc.pl.umap(
        adata, color=["modality", "celltype"], palette=PALETTE, alpha=alpha,
        size=point_size, legend_fontsize=legend_fontsize, show=False, return_fig=False,
    )
    fig = axes[0].figure
    if figsize is not None:
        fig.set_size_inches(*figsize)
    for ax in axes:
        ax.title.set_fontsize(title_fontsize)
        ax.xaxis.label.set_fontsize(xlabel_fontsize)
        ax.yaxis.label.set_fontsize(ylabel_fontsize)
        for collection in ax.collections:
            collection.set_rasterized(True)
    return fig


def plot_plan(inputs, *, figsize=(6, 6), title_fontsize=12,
              xlabel_fontsize=10, ylabel_fontsize=10, tick_fontsize=11, vmin=1e-8):
    """Original cell ordering/log color scale; RNA rows and ATAC columns."""
    rows = np.concatenate([np.flatnonzero(inputs["rna_labels"] == label) for label in CELLTYPE_ORDER])
    cols = np.concatenate([np.flatnonzero(inputs["atac_labels"] == label) for label in CELLTYPE_ORDER])
    assert len(rows) == len(inputs["rna_ids"]) and len(cols) == len(inputs["atac_ids"])
    ordered = inputs["plan"][np.ix_(rows, cols)].copy()
    ordered[ordered == 0] = vmin
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(ordered, cmap="magma", norm=LogNorm(vmin=vmin, vmax=ordered.max()))
    ax.set_xlabel("ATAC cells", fontsize=xlabel_fontsize)
    ax.set_ylabel("RNA cells", fontsize=ylabel_fontsize)
    ax.set_title("Transport plan ordered by cell type", fontsize=title_fontsize)
    for labels, axis in [(inputs["rna_labels"], "y"), (inputs["atac_labels"], "x")]:
        sizes = np.array([(labels == label).sum() for label in CELLTYPE_ORDER])
        bounds = np.cumsum(sizes)
        centers = np.r_[0, bounds[:-1]] + sizes / 2 - .5
        for boundary in bounds[:-1]:
            if axis == "y":
                ax.axhline(boundary - .5, color="white", linewidth=1)
            else:
                ax.axvline(boundary - .5, color="white", linewidth=1)
        if axis == "y":
            ax.set_yticks(centers, CELLTYPE_ORDER, fontsize=tick_fontsize)
        else:
            ax.set_xticks(centers, CELLTYPE_ORDER, rotation=45, ha="right", fontsize=tick_fontsize)
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04).set_label("Transport mass")
    fig.tight_layout()
    return fig


def save_figure(fig, folder, name, dpi=200):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(folder / f"{name}.{extension}", dpi=dpi, bbox_inches="tight")
