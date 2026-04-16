import os

import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA
import numpy as np
import scanpy as sc
import muon as mu
from anndata import AnnData


def load_data(data_name, batches=None, celltypes=None, pathprefix=""):
    def keep_categories(categories, cat_name):
        for mod, cat_list in categories.items():
            mask = np.any([mdata[mod].obs[cat_name] == b for b in cat_list], axis=0)
            mdata.mod[mod] = mdata[mod][mask].copy()
            mdata[mod].obs[cat_name] = pd.Categorical(mdata[mod].obs[cat_name].values)
        mdata.update()

    if data_name == "cline":
        mdata = mu.read(os.path.join(pathprefix, "data/raw_celllines.h5mu"))
    elif data_name.startswith("pbmc"):
        mdata = mu.read(os.path.join(pathprefix, "data/pbmc_sp_ready.h5mu"))
    elif data_name == "multi_opp":
        mdata = mu.read(os.path.join(pathprefix, "data/openproblems_ready.h5mu"))
    elif data_name.startswith("cite_opp"):
        mdata = mu.read(os.path.join(pathprefix, "data/cite_opp_ready.h5mu"))
        for mod in mdata.mod:
            for entry in ["celltype", "fine_celltype"]:
                mdata.mod[mod].obs[entry] = mdata.obs[entry]
    else:
        raise ValueError("data name \'{}\' not recognized")
    for n, v in zip(["batch", "celltype"], [batches, celltypes]):
        if v is not None:
            keep_categories(v, n)
    mdata.obs["celltype"] = mdata.mod["rna"].obs["celltype"]
    for mod in mdata.mod:
        if "batch" not in mdata[mod].obs.keys():
            mdata[mod].obs["batch"] = pd.Categorical(
                mdata[mod].shape[0] * ["unique_batch"]
            )
    return mdata


def subset_obs_names(mdata, frac):
    obs_names = []
    groupby = "celltype"
    for cat in mdata.obs[groupby].cat.categories:
        view = mdata[mdata.obs[groupby] == cat]
        new_n = np.ceil(view.n_obs * frac).astype(int)
        obs_names.append(
            np.random.choice(view.obs_names.values, size=new_n, replace=False))
    obs_names = np.concatenate(obs_names)
    return obs_names


def qc_filter(adata: AnnData,
              min_cells: int = 15,
              min_features: int = 200, max_features: int = 20000):
    """

    :param adata: Unimodal data
    :param min_cells:
    :param min_features:
    :param max_features:
    :return:
    """
    # filter features
    sc.pp.filter_genes(adata, min_cells=min_cells)

    # filter cells
    sc.pp.filter_cells(adata, min_genes=min_features)


def apply_qc_filter(umodal_adata: AnnData, mod, qc_cfg):
    if mod == "adt":
        print("No addtional QC needed for now on adt data")
    else:
        print("Applying QC filters to data from the {} modality".format(mod))
        init_shape = umodal_adata.shape
        qc_filter(umodal_adata, **qc_cfg)
        end_shape = umodal_adata.shape
        print("Started with {} cells and {} features and ended with {} cells "
              "and {} features".format(*init_shape, *end_shape))


def normalize_rna(adata: AnnData, target_sum=None):
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)


def normalize_data(umodal_adata: AnnData, mod, **kwargs):
    if mod == "rna":
        normalize_rna(umodal_adata, **kwargs)
    elif mod == "atac":
        # todo: check best practices for atac normalization
        # mu.atac.pp.tfidf(umodal_adata, **kwargs)
        normalize_rna(umodal_adata, **kwargs)
    elif mod == "adt":
        mu.prot.pp.clr(umodal_adata, axis=1)


def umodal_process(umodal_adata: AnnData, mod):
    # Normalize data
    if not issparse(umodal_adata.X):
        umodal_adata.X = umodal_adata.X.astype("float32")
    umodal_adata.layers["counts"] = umodal_adata.X.copy()
    normalize_data(umodal_adata, mod=mod)

    # Do variable selection on normalized data
    if mod == "rna":
        sc.pp.highly_variable_genes(umodal_adata, flavor="seurat", inplace=True)
        umodal_adata.var["variability_score"] = umodal_adata.var["dispersions_norm"].copy()
    elif mod == "atac":
        # todo: check best practices. cal_var(umodal_adata, show=False, save=None)
        sc.pp.highly_variable_genes(umodal_adata, flavor="seurat", inplace=True)
        umodal_adata.var["variability_score"] = umodal_adata.var[
            "dispersions_norm"].copy()
    elif mod == "adt":
        # dummy score to preserve the order of features
        umodal_adata.var["variability_score"] = - np.arange(umodal_adata.shape[1])
    umodal_adata.layers["scaled"] = umodal_adata.X.copy()
    sc.pp.scale(umodal_adata, layer="scaled")
    umodal_adata.obsm["X_pca"] = sc.tl.pca(umodal_adata.layers["scaled"],
                                           n_comps=50)


def get_rna_gene_act(mdata, n_pcs):
    rna_genes = list(mdata["rna"].var_names)
    ga_genes = list(mdata["atac"].uns['gene_activities_var_names'])
    cm_genes = [g for g in rna_genes if g in ga_genes]
    x_cm_idx = np.array([rna_genes.index(g) for g in cm_genes])
    y_cm_idx = np.array([ga_genes.index(g) for g in cm_genes])
    full_cm_x = mdata["rna"].X[:, x_cm_idx]
    full_cm_y = mdata["atac"].obsm["gene_activities"][:, y_cm_idx]
    if n_pcs is not None:
        if issparse(full_cm_x):
            full_cm_x = full_cm_x.toarray()
        if issparse(full_cm_y):
            full_cm_y = full_cm_y.toarray()
        prior_pca = PCA(n_components=n_pcs).fit_transform(
            np.concatenate([full_cm_x, full_cm_y], axis=0)
        )
        n_x = full_cm_x.shape[0]
        return prior_pca[:n_x], prior_pca[n_x:], None
    return full_cm_x, full_cm_y, cm_genes


def get_rna_proteins(mdata, gene_prot_names):
    gene_names, prot_names = [], []
    for k, val in gene_prot_names.items():
        if type(val) == str:
            gene_names.append(val)
            prot_names.append(k)
        else:
            gene_names += val
            prot_names += len(val) * [k]
    rna_data = mdata["rna"][:, gene_names].X
    prot_data = mdata["adt"][:, prot_names].X
    return rna_data, prot_data

def process_prior_data(prior_data):
    mean = prior_data.mean(axis=1).reshape(-1, 1)
    prior_data -= mean
    prior_data /= np.linalg.norm(prior_data, axis=1, keepdims=True)
    return prior_data


def add_split(mdata, train_frac, allowed_ctps, seed, sample=None):
    np.random.seed(seed)
    # facile à rendre plus général avec les batchs, il faut ajouter cat_key comme arg
    for mod in mdata.mod.keys():
        if allowed_ctps[mod] is not None:
            keep_ctp = allowed_ctps[mod] + allowed_ctps.bridge
            mdata.mod[mod] = mdata[mod][mdata[mod].obs["celltype"].isin(
                keep_ctp)].copy()
    mdata.update()
    if allowed_ctps.bridge is None:
        train_obs_names = subset_obs_names(mdata, train_frac)
    else:
        train_obs_names = subset_obs_names(
            mdata=mdata[mdata.obs["celltype"].isin(allowed_ctps.bridge)],
            frac=train_frac)
    mdata.obs["paired_mask"] = False
    mdata.obs.loc[train_obs_names, "paired_mask"] = True
    # remove cells which are not paired and from ctp allowed in bridge but not in mod
    for mod in mdata.mod.keys():
        if allowed_ctps[mod] is not None:
            mask = (mdata[mod].obs["celltype"].isin(allowed_ctps[mod]) |
                    mdata.obs["paired_mask"].loc[mdata[mod].obs_names])
            mdata.mod[mod] = mdata[mod][mask].copy()
    mdata.update()
    if sample is not None:
        for mod in sample.keys():
            if mod not in mdata.mod.keys():
                raise ValueError(f"Modality {mod} not found in mdata")
            if sample[mod] is not None:
                for ctp, n_samples in sample[mod].items():
                    if ctp not in mdata[mod].obs["celltype"].cat.categories:
                        raise ValueError(f"Cell type {ctp} not found in modality {mod}")
                    # keep only n_samples cells of that celltype, just subsample mdata
                    # paired_mask doesn't need to be modified
                    mask = mdata[mod].obs["celltype"] == ctp
                    if mask.sum() < n_samples:
                        raise ValueError(f"Not enough cells of type {ctp} "
                                         f"in modality {mod}")
                    rm_obs_names = np.random.choice(
                        mdata[mod].obs_names[mask], size=mask.sum() -n_samples,
                        replace=False)
                    mdata.mod[mod] = mdata[mod][~mdata[mod].obs_names.isin(
                        rm_obs_names)].copy()
        mdata.update()


def preprocess_mdata(mdata, data_cfg, process=True):
    # Subsample data just for smaller training set
    if data_cfg.spl_frac < 1.:
        mdata = mdata[mdata.obs_names.isin(
            subset_obs_names(mdata, data_cfg.spl_frac)
        )].copy()
        mdata.update()

    # Basic QC filters
    for mod in mdata.mod.keys():
        apply_qc_filter(mdata[mod], mod, data_cfg["QC"][mod])
        mdata.update()
    # remove cells with no expression on protein genes (for cite-seq only)
    if "adt" in mdata.mod.keys():
        prot_genes = []
        for g in data_cfg.gene_prot_names.values():
            if type(g) == str:
                prot_genes.append(g)
            else:
                prot_genes += g
        rna_keep = mdata["rna"][:, prot_genes].X.sum(axis=1) > 0
        mdata.mod["rna"] = mdata["rna"][rna_keep].copy()
    mu.pp.intersect_obs(mdata)
    mdata.update()

    # Compute train/test masks
    if len(data_cfg.splits) > 1:
        raise ValueError("Only one split is supported from now on")
    for split_name, split_cfg in data_cfg.splits.items():
        add_split(mdata, **split_cfg)

    if process:
        # Normalize data and compute feature selection scores
        for mod in mdata.mod.keys():
            umodal_process(mdata[mod], mod)
            mdata.update()

        # add prior cost
        if "atac" in mdata.mod.keys():
            prior_x, prior_y, _ = get_rna_gene_act(mdata, n_pcs=data_cfg.prior_n_pcs)
            mod_2 = "atac"
        else:  # means it's adt
            prior_x, prior_y = get_rna_proteins(mdata, data_cfg.gene_prot_names)
            mod_2 = "adt"
        mdata["rna"].obsm["prior_data"] = process_prior_data(prior_x)
        mdata[mod_2].obsm["prior_data"] = process_prior_data(prior_y)
    return mdata
