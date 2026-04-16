import anndata as ad
import pandas as pd
import numpy as np
from scipy.stats import ranksums


def iterate_on_top_differential_vars(
    traverse_adata: ad.AnnData,
    key: str,
    title_col: str = "title",
    order_col: str = "order",
    gene_symbols: str | None = None,
    score_threshold: float = 0.0,
) -> list[tuple[str, pd.Series]]:
    """Create an iterator of top differential variables per latent dimension.

    This function processes differential analysis results to create an organized
    list of top differentially expressed genes for each latent dimension,
    sorted by their effect scores and organized by dimension.

    Parameters
    ----------
    traverse_adata
        AnnData object with differential analysis results from `calculate_differential_vars`.
        Must contain differential effect data for the specified `key`.
    key
        Key prefix for the differential variables in `traverse_adata`.
        Should correspond to a key used in `find_differential_effects` or `calculate_differential_vars`.
        Common value: "combined_score".
    title_col
        Column name in `traverse_adata.obs` containing dimension titles.
        These titles will be used in the output dimension names.
    order_col
        Column name in `traverse_adata.obs` containing dimension ordering.
    gene_symbols
        Column name in `traverse_adata.var` containing gene symbols.
        If None, uses the index of `traverse_adata.var` (usually gene IDs).
        Useful for converting between gene IDs and readable gene names.
    score_threshold
        Minimum score threshold to include genes in the results.
        Only genes with scores above this threshold will be included.

    Returns
    -------
    list[tuple[str, pd.Series]]
        List of tuples, where each tuple contains:
        - str: Dimension title with direction indicator (e.g., "Cell Cycle+", "Cell Cycle-")
        - pd.Series: Series of gene scores for that dimension/direction, sorted descending

        The list is sorted by dimension order, with each dimension appearing at most twice
        (once for positive effects, once for negative effects).

    Raises
    ------
    KeyError
        If required columns or differential effect data are missing.
    ValueError
        If the specified key doesn't exist in the AnnData object.

    Notes
    -----
    The function performs the following steps:
    1. Extracts positive and negative differential effects for the specified key
    2. Maps gene names to symbols if `gene_symbols` is provided
    3. Filters genes by score threshold
    4. Organizes results by dimension and direction (positive/negative)
    5. Returns a list sorted by dimension order

    **Output Structure:**

    Each dimension appears twice in the results - once for positive effects
    and once for negative effects. The direction is indicated by "+" or "-"
    appended to the dimension title.

    Only dimensions with at least one gene above the threshold are included.

    Examples
    --------
    >>> # Basic iteration over top differential variables
    >>> top_vars = iterate_on_top_differential_vars(traverse_adata, "combined_score")
    >>> for dim_title, gene_scores in top_vars:
    ...     print(f"{dim_title}: {len(gene_scores)} genes")
    ...     print(f"Top genes: {gene_scores.head().index.tolist()}")
    >>> # With custom parameters and gene symbols
    >>> top_vars = iterate_on_top_differential_vars(
    ...     traverse_adata, "max_possible", gene_symbols="gene_symbol", score_threshold=1.0
    ... )
    >>> # Create a summary of results
    >>> for dim_title, gene_scores in top_vars:
    ...     print(f"{dim_title}: {gene_scores.head().index.tolist()}")
    """
    df_pos = traverse_adata.varm[f"{key}_traverse_effect_pos"].copy()
    df_neg = traverse_adata.varm[f"{key}_traverse_effect_neg"].copy()

    if gene_symbols is not None:
        gene_name_mapping = dict(zip(traverse_adata.var.index, traverse_adata.var[gene_symbols], strict=False))
    else:
        gene_name_mapping = dict(zip(traverse_adata.var.index, traverse_adata.var.index, strict=False))
    df_pos.index = df_pos.index.map(gene_name_mapping)
    df_neg.index = df_neg.index.map(gene_name_mapping)

    de_info = dict(
        **{
            (str(k) + "+"): v.sort_values(ascending=False).where(lambda x: x > score_threshold).dropna()
            for k, v in df_pos.to_dict(orient="series").items()
        },
        **{
            (str(k) + "-"): v.sort_values(ascending=False).where(lambda x: x > score_threshold).dropna()
            for k, v in df_neg.to_dict(orient="series").items()
        },
    )

    return [
        (f"{row[title_col]}{direction}", de_info[f"{row['dim_id']}{direction}"])
        for i, row in traverse_adata.obs[["dim_id", order_col, title_col]]
        .drop_duplicates()
        .sort_values(order_col)
        .iterrows()
        for direction in ["-", "+"]
        if len(de_info[f"{row['dim_id']}{direction}"]) > 0
    ]


def tfs_by_atac_dim(atac_dim_info, scanned_df, dims=None,
                    enrich=False, all_peaks=None, min_targets=0, pval_thres=0.05):
    """
    For each (selected) dimension, return:
      - n_features: #peaks with score >= DR_thres
      - tfs:
          enrich=False -> pd.Series indexed by TF with aggregated scanned score (max), sorted desc
          enrich=True  -> pd.Series indexed by TF with ranksums statistic (targets > others),
                          filtered by pval_thres and sorted desc

    enrich=True requires all_peaks (peak universe). Missing peaks in dim => score 0.
    """
    scanned_df = scanned_df.copy()
    scanned_df["seqname"] = scanned_df["seqname"].str.replace("_", "-", regex=False)

    if dims is None:
        selected = atac_dim_info
    else:
        if isinstance(dims, (str, int)):
            dims = [dims]
        selected = (
            [atac_dim_info[i] for i in dims]
            if all(isinstance(d, int) for d in dims)
            else [(t, s) for (t, s) in atac_dim_info if t in set(dims)]
        )

    out = {}

    # -------------------------
    # enrich = False (as before)
    # -------------------------
    if not enrich:
        for title, scores in selected:
            peaks = scores.index

            tf_scores = (
                scanned_df.loc[scanned_df["seqname"].isin(peaks), ["factors_direct", "score"]]
                .dropna()
                .drop_duplicates()
                .groupby("factors_direct")["score"]
                .max()
                .sort_values(ascending=False)
            )

            out[title] = tf_scores
        return out

    # -------------------------
    # enrich = True
    # -------------------------
    if all_peaks is None:
        raise ValueError("When enrich=True, you must provide all_peaks (list-like).")
    all_peaks = pd.Index(pd.unique(pd.Series(all_peaks).dropna().astype(str)))

    # TF -> set(bound peaks), restricted to all_peaks
    tf_to_peaks = (
        scanned_df[["factors_direct", "seqname"]]
        .dropna()
        .assign(factors_direct=lambda d: d["factors_direct"].astype(str),
                seqname=lambda d: d["seqname"].astype(str))
        .query("seqname in @all_peaks")
        .groupby("factors_direct")["seqname"]
        .apply(lambda s: set(s))
    )

    for title, scores in selected:
        # full score vector over all_peaks (missing => 0)
        s = pd.Series(0.0, index=all_peaks)
        s.update(scores.astype(float).rename(str))

        all_vals = s.to_numpy()
        n_all = len(all_peaks)

        kept_stats = {}
        for tf, peaks in tf_to_peaks.items():
            if len(peaks) < min_targets:
                continue

            idx = all_peaks.get_indexer(list(peaks))
            idx = idx[idx >= 0]
            if len(idx) < min_targets or len(idx) == n_all:
                continue

            x = all_vals[idx]  # TF-bound peaks
            mask = np.ones(n_all, dtype=bool)
            mask[idx] = False
            y = all_vals[mask]  # all other peaks

            stat, pval = ranksums(x, y, alternative="greater")  # one-sided: targets > others
            if pval < pval_thres:
                kept_stats[tf] = pval  # could also store -np.log10(pval), median diff, etc.
        out[title] = pd.Series(kept_stats).sort_values(ascending=False)

    return out


def tfs_by_rna_dim(
    rna_dim_info, regulon_df, dims=None,
    enrich=False, all_genes=None, min_targets=5,
    pval_thres=0.05,
):
    """
    Returns the SAME output structure whether enrich is True or False:
      out[dim_title] = {"n_genes": int, "tfs": [tf1, tf2, ...]}

    enrich=False:
      TF is kept if it regulates >=1 gene with score >= DR_thres.

    enrich=True:
      For each TF, compare scores of its target genes vs all other genes (within all_genes),
      where missing genes in the dim are treated as score 0.
      One-sided test: targets have higher scores than others.
      Keep TFs with pval < pval_thres and >= min_targets targets.
    """
    # select dims
    if dims is None:
        selected = rna_dim_info
    else:
        if isinstance(dims, (str, int)):
            dims = [dims]
        selected = (
            [rna_dim_info[i] for i in dims]
            if all(isinstance(d, int) for d in dims)
            else [(t, s) for (t, s) in rna_dim_info if t in set(dims)]
        )

    regulon = regulon_df[["source", "target"]].dropna().drop_duplicates()
    regulon["source"] = regulon["source"].astype(str)
    regulon["target"] = regulon["target"].astype(str)

    if not enrich:
        gene_to_tfs = regulon.groupby("target")["source"].unique()
        out = {}
        for title, scores in selected:
            genes = scores.index
            tfs = (
                gene_to_tfs.reindex(genes.astype(str))
                .dropna()
                .explode()
                .dropna()
                .unique()
                .tolist()
            )
            out[title] = sorted(map(str, tfs))
        return out

    # enrich=True
    if all_genes is None:
        raise ValueError("When enrich=True, you must provide all_genes (list-like).")
    all_genes = pd.Index(pd.unique(pd.Series(all_genes).dropna().astype(str)))

    # TF -> set(target genes), restricted to all_genes
    tf_to_targets = (
        regulon.query("target in @all_genes")
        .groupby("source")["target"]
        .apply(lambda s: set(s))
    )

    out = {}
    for title, scores in selected:
        # full score vector over all_genes (missing => 0)
        s = pd.Series(0.0, index=all_genes)
        s.update(scores.astype(float).rename(str))


        kept_stats = {}
        all_vals = s.to_numpy()
        n_all = len(all_genes)

        for tf, tgts in tf_to_targets.items():
            if len(tgts) < min_targets:
                continue

            idx = all_genes.get_indexer(list(tgts))
            idx = idx[idx >= 0]
            if len(idx) < min_targets or len(idx) == n_all:
                continue

            x = all_vals[idx]  # targets
            mask = np.ones(n_all, dtype=bool)
            mask[idx] = False
            y = all_vals[mask]  # others

            stat, pval = ranksums(x, y, alternative="greater") # one-sided: targets > others

            if pval < pval_thres:
                kept_stats[tf] = pval

        out[title] = pd.Series(kept_stats).sort_values(ascending=False)
    return out
