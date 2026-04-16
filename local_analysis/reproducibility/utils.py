import numpy as np
from matplotlib.colors import PowerNorm, LogNorm
from collections.abc import Mapping
import numpy as np
import matplotlib.pyplot as plt

def get_top_links(A, dim_name, k, mode, row_names, col_names):
    "For a given dim number in A's rows, return the top interactions ie columns with highest entries in that row"

    def topk_idx(x, k, mode):
        """
        Return indices of the top-k entries of x according to mode.
    
        mode:
          - "abs" : largest absolute values (any sign)
          - "pos" : largest positive values only
          - "neg" : most negative values only (largest |value|)
        """
        x = np.asarray(x)

        signs = np.sign(x)
        if mode == "abs":
            scores = np.abs(x)
            mask = np.ones_like(x, dtype=bool)
    
        elif mode == "pos":
            mask = x > 0
            scores = x
    
        elif mode == "neg":
            mask = x < 0
            scores = -x   # so "largest" = most negative
    
        else:
            raise ValueError("mode must be one of {'abs', 'pos', 'neg'}")
    
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return np.array([], dtype=int)
    
        top = idx[np.argpartition(scores[idx], -k)[-k:]]
        order = np.argsort(scores[top])[::-1]
        return top[order], signs[top][order] * scores[top][order]
    
    row_n = row_names.index(dim_name)
    top_indexes, top_scores = topk_idx(x=A[row_n], k=k, mode=mode)
    return [col_names[n] for n in top_indexes], top_scores


def plot_ordered_transport_plan(
    heat_mtx,
    celltypes,
    ctypes_ordered,
    celltypes_2=None,
    ctypes_ordered_2=None,
    normalize_rows=False,
    cmap="magma",
    figsize=(7, 7),
    show_boundaries=True,
    show_celltype_ticks=True,
    tick_fontsize=11,
    linecolor="white",
    linewidth=1.0,
    title=None,
    norm_method="log",
    power=0.4,
    vmin=1e-8,
    vmax=None,
    save_path=None,
    xlabel="RNA cells",
    ylabel="ATAC cells"
):
    """
    Plot a transport/matching matrix after reordering rows and columns by cell type.

    Parameters
    ----------
    heat_mtx : array-like, shape (n1, n2)
        Transport or matching matrix.
    celltypes : array-like, shape (n1,)
        Cell type labels for rows.
    ctypes_ordered : list
        Desired order of row cell types.
    celltypes_2 : array-like, shape (n2,), optional
        Cell type labels for columns. If None, uses `celltypes`.
    ctypes_ordered_2 : list, optional
        Desired order of column cell types. If None, uses `ctypes_ordered`.
    normalize_rows : bool, default=False
        If True, row-normalize the reordered matrix before plotting.
    cmap : str, default="magma"
        Matplotlib colormap.
    figsize : tuple, default=(7, 7)
        Figure size.
    show_boundaries : bool, default=True
        Whether to draw separator lines between cell type blocks.
    show_celltype_ticks : bool, default=True
        Whether to place ticks at block centers with cell type names.
    tick_fontsize : int, default=11
        Font size for tick labels.
    linecolor : str, default="white"
        Color of separator lines.
    linewidth : float, default=1.0
        Width of separator lines.
    title : str, optional
        Plot title.
    xlabel, ylabel : str, optional
        Axis labels.
    vmin, vmax : float, optional
        Color scale limits.
    save_path : str, optional
        If provided, save figure there.

    Returns
    -------
    ordered_mtx : np.ndarray
        Reordered matrix.
    row_order : np.ndarray
        Row permutation used.
    col_order : np.ndarray
        Column permutation used.
    fig, ax
    """
    heat_mtx = np.asarray(heat_mtx)
    celltypes = np.asarray(celltypes)

    if celltypes_2 is None:
        celltypes_2 = celltypes
        ctypes_ordered_2 = ctypes_ordered
    else:
        celltypes_2 = np.asarray(celltypes_2)
        if ctypes_ordered_2 is None:
            raise ValueError("If celltypes_2 is provided, ctypes_ordered_2 must also be provided.")

    if heat_mtx.shape[0] != len(celltypes):
        raise ValueError("heat_mtx.shape[0] must match len(celltypes)")
    if heat_mtx.shape[1] != len(celltypes_2):
        raise ValueError("heat_mtx.shape[1] must match len(celltypes_2)")

    # Build row/column order by concatenating indices celltype by celltype
    row_groups = [np.where(celltypes == ct)[0] for ct in ctypes_ordered]
    col_groups = [np.where(celltypes_2 == ct)[0] for ct in ctypes_ordered_2]

    row_order = np.concatenate(row_groups) if len(row_groups) > 0 else np.array([], dtype=int)
    col_order = np.concatenate(col_groups) if len(col_groups) > 0 else np.array([], dtype=int)

    ordered_mtx = heat_mtx[np.ix_(row_order, col_order)].copy()

    if normalize_rows:
        row_sums = np.nansum(ordered_mtx, axis=1, keepdims=True)
        ordered_mtx = np.divide(
            ordered_mtx,
            row_sums,
            out=np.full_like(ordered_mtx, np.nan, dtype=float),
            where=row_sums > 0
        )

    fig, ax = plt.subplots(figsize=figsize)
    from matplotlib.colors import PowerNorm, LogNorm
    if norm_method == "log":
        ordered_mtx[ordered_mtx == 0.] = vmin
        im = ax.imshow(
            ordered_mtx,
            cmap=cmap,
            norm=LogNorm(vmin=vmin, vmax=ordered_mtx.max())
            )
    else:
        im = ax.imshow(
            ordered_mtx,
            cmap=cmap,
            norm=PowerNorm(gamma=power)
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is None:
        title = "Transport plan ordered by cell type"
        if normalize_rows:
            title += " (row-normalized)"
    ax.set_title(title)

    # Draw boundaries between groups
    if show_boundaries:
        row_sizes = [len(g) for g in row_groups]
        col_sizes = [len(g) for g in col_groups]

        row_bounds = np.cumsum(row_sizes)[:-1]
        col_bounds = np.cumsum(col_sizes)[:-1]

        for b in row_bounds:
            ax.axhline(b - 0.5, color=linecolor, linewidth=linewidth)
        for b in col_bounds:
            ax.axvline(b - 0.5, color=linecolor, linewidth=linewidth)

    # Put ticks at block centers
    if show_celltype_ticks:
        row_sizes = [len(g) for g in row_groups]
        col_sizes = [len(g) for g in col_groups]

        row_starts = np.cumsum([0] + row_sizes[:-1])
        col_starts = np.cumsum([0] + col_sizes[:-1])

        row_centers = row_starts + np.array(row_sizes) / 2 - 0.5
        col_centers = col_starts + np.array(col_sizes) / 2 - 0.5

        ax.set_yticks(row_centers)
        ax.set_yticklabels(ctypes_ordered, fontsize=tick_fontsize)

        ax.set_xticks(col_centers)
        ax.set_xticklabels(
            ctypes_ordered_2,
            rotation=45,
            ha="right",
            fontsize=tick_fontsize
        )
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Transport mass" if not normalize_rows else "Row-normalized transport mass")

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return ordered_mtx, row_order, col_order, fig, ax