import os
import shutil

import anndata
import muon as mu
import scanpy as sc
import torch
from pykeops.torch import LazyTensor
import pykeops
pykeops.set_verbose(True)
import traceback
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
import wandb
from flatten_dict import flatten

from semipaired.trainer import Adam_full_trainer, Bfgs_trainer
from semipaired.iot_model import LassoIOT, LowrankIOT, RidgeIOT
from benchmark.metrics import eval_distance_labels
from benchmark.plots import plot_ctype_dist_mtx, plot_full_dist_mtx, plot_confusion_mtx, plot_plan_ctp_ub
from benchmark.preprocessing import load_data, preprocess_mdata, get_rna_gene_act
from benchmark.baselines.seurat_runner import SeuratRunner
from benchmark.baselines.midas import MidasRunner
from benchmark.baselines.scmomat import ScMoMaTRunner
from benchmark.baselines.multivi import MultiVIRunner


def make_tensor(array, device, float=True):
    if issparse(array):
        array = array.todense()
    if float:
        return torch.tensor(array, dtype=torch.float32, device=device)
    else:
        return torch.tensor(array, device=device)


def prepro_wrap(data_name, exp_root_path, cfg, process=True):
    mdata = load_data(data_name=data_name,
                      batches=cfg.preprocessing.batches,
                      celltypes=cfg.preprocessing.celltypes)
    data = preprocess_mdata(mdata=mdata,
                            data_cfg=cfg.preprocessing,
                            process=process)
    data.uns["dataset_name"] = data_name
    if exp_root_path is not None:
        data.write(os.path.join(exp_root_path, "data_processed.h5mu"))
    else:
        return data


def extract_split_data(data_path, lbl_names):
    mdata = mu.read(str(data_path))
    modalities = list(mdata.mod.keys())
    if modalities[1] == "rna":
        modalities = modalities[::-1]
    # Load split, subset mdata and adjust X and Y masks
    kept_x_cells = mdata.mod[modalities[0]].obs_names
    x_train_mask = mdata.obs.loc[kept_x_cells, "paired_mask"].values
    kept_y_cells = mdata.mod[modalities[1]].obs_names
    y_train_mask = mdata.obs.loc[kept_y_cells, "paired_mask"].values

    # since the two modalities might be unpaired/unbalanced get labels separately
    labels = {"x": {annot_name: mdata[modalities[0]].obs[annot_name].values
                    for annot_name in lbl_names},
              "y": {annot_name: mdata[modalities[1]].obs[annot_name].values
                    for annot_name in lbl_names}}

    # Get indices of cells in the test set which are paired, indices are with respect
    # to the test set so after taking the opposite of the training mask
    x_test_names = mdata[modalities[0]].obs_names[~x_train_mask]
    y_test_names = mdata[modalities[1]].obs_names[~y_train_mask]
    cm_obs = set(x_test_names).intersection(set(y_test_names))
    x_test_pairs = np.array([np.where(x_test_names == name)[0][0] for name in cm_obs])
    y_test_pairs = np.array([np.where(y_test_names == name)[0][0] for name in cm_obs])
    return (mdata,
            modalities,
            x_train_mask,
            y_train_mask,
            labels,
            x_test_pairs,
            y_test_pairs)


def load_inputs(input_cfg, data_path, use_gpu, use_keops, lbl_names):
    device = torch.device("cuda"
                          if (torch.cuda.is_available() and use_gpu)
                          else "cpu")
    print("Retrieving data set")
    (mdata,
     modalities,
     x_train_mask,
     y_train_mask,
     labels,
     x_test_pairs,
     y_test_pairs) = extract_split_data(data_path=data_path, lbl_names=lbl_names)

    feature_names, prior_data, X_full, Y_full = format_input_data(
        mdata=mdata,
        x_train_mask=x_train_mask,
        y_train_mask=y_train_mask,
        input_cfg=input_cfg,
        device=device,
        use_keops=use_keops,
        modalities=modalities)
    print("Data extracted")

    return (feature_names,
            modalities,
            labels,
            prior_data,
            X_full,
            Y_full,
            x_train_mask,
            y_train_mask,
            x_test_pairs,
            y_test_pairs,
            device)

def compute_prior_cost(prior_x, prior_y, use_keops, device):
    if use_keops:
        X_i = LazyTensor(make_tensor(prior_x[:, None, :], device=device))
        Y_j = LazyTensor(make_tensor(prior_y[None, :, :], device=device))
        dot_product = X_i | Y_j
        # prior data is already centered and scaled so dot prod = correlation
        cost = 1 - dot_product
        cost_mean = (cost.sum(dim=1).sum() /
                     (cost.shape[0] * cost.shape[1]))
    else:
        cost = make_tensor(1 - np.dot(prior_x, prior_y.T), device=device)
        cost_mean = cost.mean()
    cost /= cost_mean
    return cost


def get_prior_data(mdata, x_mask, y_mask, modalities, use_keops, device):
    prior_x = mdata[modalities[0]].obsm["prior_data"][x_mask, :]
    prior_x[np.isnan(prior_x)] = 0
    prior_y = mdata[modalities[1]].obsm["prior_data"][y_mask, :]
    prior_y[np.isnan(prior_y)] = 0
    cost = compute_prior_cost(prior_x=prior_x,
                              prior_y=prior_y,
                              use_keops=use_keops,
                              device=device)
    prior_data = {"cost": cost,
                  "x": make_tensor(prior_x, device="cpu"),
                  "y": make_tensor(prior_y, device="cpu")}
    # Keep prior data on cpu since we'll only eventually use them for
    # large scale prediction on cpu
    print("Done computing prior cost")
    return prior_data


def format_input_data(mdata, x_train_mask, y_train_mask, input_cfg, device, use_keops,
                      modalities):
    # get prior cost before subsetting hvg genes
    if input_cfg.use_prior:
        prior_data = {"train": get_prior_data(mdata=mdata,
                                              x_mask=x_train_mask,
                                              y_mask=y_train_mask,
                                              modalities=modalities,
                                              use_keops=use_keops,
                                              device=device),
                      "test": get_prior_data(mdata=mdata,
                                             x_mask=~x_train_mask,
                                             y_mask=~y_train_mask,
                                             modalities=modalities,
                                             use_keops=use_keops,
                                             device=device)
                      }
    else:
        prior_data = None

    input_data = {}
    for mod in modalities:
        if input_cfg[mod].n_features is not None:
            path_keep_features = f"data/prior_features/{mdata.uns['dataset_name']}/{mod}_keep_features.npy"
            keep_features = None
            if os.path.exists(path_keep_features):
                keep_features = np.load(path_keep_features)
            mdata.mod[mod] = keep_hvg_only(adata=mdata.mod[mod],
                                           nb_features=input_cfg[mod].n_features,
                                           keep_features=keep_features)
        if input_cfg[mod]["entry"] == "raw":
            input_data[mod] = mdata[mod].layers["counts"]
        elif input_cfg[mod]["entry"] == "norm":
            input_data[mod] = mdata[mod].X
        elif input_cfg[mod]["entry"] == "scaled":
            input_data[mod] = mdata[mod].layers["scaled"]
        elif input_cfg[mod]["entry"] == "pca":
            input_data[mod] = mdata[mod].obsm["X_pca"]
        elif input_cfg[mod]["entry"] == "harmony":
            try:
                input_data[mod] = mdata[mod].obsm["X_harmony"].values
            except:
                input_data[mod] = mdata[mod].obsm["X_harmony"]
        elif input_cfg[mod]["entry"] == "drvi":
            input_data[mod] = mdata[mod].obsm["X_drvi"]
        elif "scVI" in input_cfg[mod]["entry"]:
            input_data[mod] = mdata[mod].obsm[input_cfg[mod]["entry"]]
        elif input_cfg[mod]["entry"] == "gene_act":
            input_data[mod] = mdata[mod].obsm["gene_activities"]
    features = {mod: mdata[mod].var_names for mod in modalities}
    if "atac" in modalities and input_cfg["atac"]["entry"] == "gene_act":
        input_data["rna"], input_data["atac"], cm_genes = get_rna_gene_act(mdata)
        features = {"rna": cm_genes, "atac": cm_genes}
    return (features, prior_data,
            *(make_tensor(input_data[mod], device=device) for mod in modalities))


def keep_hvg_only(adata, nb_features, keep_features=None):
    var_annot = adata.var.sort_values(ascending=False, by='variability_score')
    nb_features = min(nb_features, len(var_annot) - 1)
    # calculate the max score to get a specific number of feature
    min_score = var_annot['variability_score'][nb_features - 1]
    mask = adata.var['variability_score'] >= min_score

    if keep_features is not None:
        mask.loc[keep_features] = True
    adata_tmp = adata[:, mask]
    return adata_tmp


def wandb_init_wrap(run_cfg, job_type, split_name, save_path, cluster_name, n_levels,
                    seed, baseline_name=None):
    root_path = save_path
    for k in range(n_levels):
        root_path = root_path.parent
    dataset_name = root_path.parent.name
    exp_name = root_path.name
    run_name = f"{save_path.parent.name}_{split_name}"
    group_name = f"{dataset_name}_{exp_name}"
    wandb_run = wandb.init(project="semi-paired",
                           config=run_cfg,
                           job_type=job_type,
                           group=group_name,
                           dir=root_path,
                           mode="offline",
                           name=run_name
                           )
    wandb.config["cluster"] = cluster_name
    wandb.config["dataset"] = dataset_name
    wandb.config["split_name"] = split_name
    wandb.config["seed"] = seed
    if baseline_name is not None:
        wandb.config["baseline_name"] = baseline_name
    return wandb_run


def IOT_wrap(run_cfg, split_name: int, save_path: str, data_path: str,
             seed: int, cluster_name: str, use_gpu: bool = True):
    """
    Initializes and trains different models to compare configurations
    :param run_cfg: config with all parameters for the run of the method
    :param split_name: indicates which train/test split mask to use
    :param save_path: string indicating the folder where the results should be saved
    :param data_path: string indicating the path to the data
    :param seed: integer indicating the seed to use for the run
    :param cluster_name: string indicating the name of the cluster to run the job
    :param use_gpu: boolean indicating whether to use the GPU
    :return:
    """
    if run_cfg.test_mode:
        run_cfg.iOT.train.max_iter = 3
        run_cfg.iOT.predict.max_iter_sink = 2
    wandb_run = wandb_init_wrap(run_cfg=flatten(run_cfg, reducer="dot"),
                                job_type="fit_eval_iOT", split_name=split_name,
                                save_path=Path(save_path), cluster_name=cluster_name,
                                seed=seed, n_levels=3)
    (feature_names,
     modalities,
     labels,
     prior_data,
     X_full,
     Y_full,
     x_train_mask,
     y_train_mask,
     x_test_pairs,
     y_test_pairs,
     device) = (
        load_inputs(input_cfg=run_cfg.input_choice,
                    data_path=data_path, use_gpu=use_gpu,
                    use_keops=run_cfg.iOT.problem.use_keops,
                    lbl_names=run_cfg.eval.lbl_names)
    )
    try:
        print(f"Starting training on split {split_name}.")
        # set the seed for reproducibility
        torch.manual_seed(seed)
        iot_model, trainer = get_problem_and_trainer(iot_cfg=run_cfg.iOT,
                                                     X_full=X_full,
                                                     Y_full=Y_full,
                                                     prior_data=prior_data,
                                                     x_train_mask=x_train_mask,
                                                     y_train_mask=y_train_mask)
        trainer.fit(iot_model)
        print("Training done, starting prediction.")
        trainer.predict(iot_model, **run_cfg.iOT.predict)
        print("Prediction done, starting eval.")
        pickle.dump(feature_names, open(os.path.join(save_path,
                                                     "feature_names.pkl"), "wb"))
    except:
        error_msg = (f"The iOT resolution on split {split_name} failed "
                     f"with the following message: {traceback.format_exc()}")
        print(error_msg)
        with (open(os.path.join(save_path, f"error_iot_traceback"), "w")
              as f):
            f.write(error_msg)
        wandb_run.finish()
        return
    try:
        with torch.no_grad():
            eval_plot_wrap(save_path=save_path, trainer=trainer, iot_model=iot_model,
                           x_paired_mask=x_train_mask, y_paired_mask=y_train_mask,
                           labels=labels, x_test_pairs=x_test_pairs, y_test_pairs=y_test_pairs,
                           modalities=modalities, **run_cfg.eval)
    except:
        error_msg = (f"The evaluation on split {split_name} failed "
                     f"with the following message: {traceback.format_exc()}")
        print(error_msg)
        with (open(os.path.join(save_path, f"error_eval_traceback"), "w")
              as f):
            f.write(error_msg)
        wandb_run.finish()


def get_problem_and_trainer(iot_cfg, X_full, Y_full, x_train_mask, y_train_mask,
                            prior_data):
    d_x = X_full.shape[1]
    d_y = Y_full.shape[1]
    n_p = int(x_train_mask.sum())
    device = X_full.device
    if prior_data is None:
        iot_cfg.problem.lamb = None
    if iot_cfg.optim_method == "adam":
        trainer = Adam_full_trainer(X_full=X_full, Y_full=Y_full, prior_data=prior_data,
                                    x_pair_mask=x_train_mask, y_pair_mask=y_train_mask,
                                    **iot_cfg.train)
    elif iot_cfg.optim_method == "l-bfgs":
        trainer = Bfgs_trainer(X_full=X_full, Y_full=Y_full, x_pair_mask=x_train_mask,
                               y_pair_mask=y_train_mask, prior_data=prior_data,
                               **iot_cfg.train)
    else:
        raise ValueError(f"Optimization method {iot_cfg.optim_method} is not "
                         f"recognized.")
    problem_cfg = {k: v for k, v in iot_cfg.problem.items()
                   if k != "regularization"}
    if iot_cfg.problem.regularization == "lasso":
        iot_model = LassoIOT(d_x=d_x, d_y=d_y, n_p=n_p, device=device,
                             **problem_cfg)
    elif iot_cfg.problem.regularization == "lowrank":
        iot_model = LowrankIOT(d_x=d_x, d_y=d_y, n_p=n_p,
                               device=device, **problem_cfg)
    elif iot_cfg.problem.regularization == "ridge":
        iot_model = RidgeIOT(d_x=d_x, d_y=d_y, n_p=n_p, device=device,
                             **problem_cfg)
    else:
        raise ValueError(f"Regularization {iot_cfg.problem.regularization} is not "
                         f"recognized.")
    return iot_model, trainer


def get_ctp_order(ctp_order, labels):
    uniq_ctp = np.unique(labels)
    if ctp_order is None:
        return uniq_ctp
    else:
        return [ctp for ctp in ctp_order if ctp in uniq_ctp]


def transport_annotations(plan, source_labels, keops, device):
    """
    Predict annotations of row samples based on the source labels of the columns
    :param plan: transport plan of size n_x * n_y
    :param source_labels: n_y array of annotations of the columns
    :return: n_x array of predicted annotations for the rows
    """
    unique_labels = np.unique(source_labels)
    row_sums = np.sum(plan, axis=1)
    cond_P_ij = plan / row_sums[:, None]

    # sample conditional probability associated to piHat
    ProjType = np.array([source_labels == lbl for lbl in unique_labels],
                        dtype=cond_P_ij.dtype)
    if keops:
        ProjType = torch.tensor(ProjType, device=device)
    # Projection onto types
    # n_type x n_cells  matrix (type indicator matrix)
    # entry ji is one if cell i has type j and zero otherwise
    cond_labels = cond_P_ij @ ProjType.T
    if keops:
        cond_labels = cond_labels.cpu().numpy()
    cond_modes = np.argmax(cond_labels, axis=1)
    predicted_labels = unique_labels[cond_modes]
    return predicted_labels


def get_knn_classification(distance, n_neighbors, labels_ref, keops):
    if keops:
        knn = distance.argKmin(K=n_neighbors, dim=1).cpu().numpy()
    else:
        knn = np.argsort(distance, axis=1)[:, :n_neighbors]
    labels_neighbors = labels_ref[knn]
    pred_counts = np.concatenate(
        [(labels_neighbors == i).sum(1, keepdims=True) for i in
         np.unique(labels_ref)], axis=1)
    pred_labels = np.unique(labels_ref)[np.argmax(pred_counts, axis=1)]
    return pred_labels


def get_split_metric_plots(save_path, plan, cost, labels, lbl_names,
                           x_pair_idx, y_pair_idx, plot_ctp, prefix, device,
                           cell_type_order=None, keops=False):
    ctp_order = {k: {annot_name: get_ctp_order(ctp_order=order,
                                               labels=labels[k][annot_name])
                     for annot_name, order in cell_type_order.items()}
                 for k in ["x", "y"]}

    metrics = ["accuracy"]
    if len(x_pair_idx)>0:
        metrics += ["foscttm", "ctp_foscttm"]
        if keops:
            print("Warning: foscttm and ctp_foscttm will throw errors because of Keops")

    plots = {}
    if plot_ctp and not keops:
        for annot_name in lbl_names:
            plots[f"Celltype {prefix} plan {annot_name}"] = (
                plot_ctype_dist_mtx(heat_mtx=plan, celltypes=labels["x"][annot_name],
                                    ctypes_ordered=ctp_order["x"][annot_name],
                                    celltypes_2=labels["y"][annot_name],
                                    ctypes_ordered_2=ctp_order["y"][annot_name],
                                    reduction="sum", cbar_label="Plan mass",
                                    save_path=os.path.join(save_path,
                                                           f"{prefix}_plan_ctp.png")))
            plots[f"Celltype {prefix} cost {annot_name}"] = (
                plot_ctype_dist_mtx(heat_mtx=cost, celltypes=labels["x"][annot_name],
                                    ctypes_ordered=ctp_order["x"][annot_name],
                                    celltypes_2=labels["y"][annot_name],
                                    ctypes_ordered_2=ctp_order["y"][annot_name],
                                    reduction="median", cbar_label="Median cost",
                                    save_path=os.path.join(save_path,
                                                           f"{prefix}_cost_ctp.png")))

    results = {}
    for direction in ["x2y", "y2x"]:
        (P_ij, C_ij), labels_i, labels_j = get_eval_input(mtxs=[plan, cost],
                                                          labels=labels,
                                                          x_pair_indices=x_pair_idx,
                                                          y_pair_indices=y_pair_idx,
                                                          direction=direction)
        # first deal with the transport plan
        predicted_labels_i = {annot_name: {
                "": transport_annotations(P_ij, labels_j[annot_name], keops=keops,
                                          device=device),
                "knn_": get_knn_classification(distance=-P_ij,
                                               n_neighbors=5,
                                               labels_ref=labels_j[annot_name],
                                               keops=keops)}
            for annot_name in lbl_names}
        pickle.dump(predicted_labels_i,
                    open(os.path.join(save_path,
                                      f"{prefix}_{direction}_predicted_labels.pkl"), "wb"))
        # plot confusion matrix only for test
        if prefix == "test":
            for annot_name, pred_dict in predicted_labels_i.items():
                for pred_name, pred_labels in pred_dict.items():
                    plot_name = f"test_{direction}_{annot_name}_{pred_name}confusion"
                    plots[plot_name] =(
                        plot_confusion_mtx(true_labels=labels_i[annot_name],
                                           predicted_labels=pred_labels,
                                           ctp_order=cell_type_order[annot_name],
                                           save_path=os.path.join(save_path,
                                                                  f"{plot_name}.png")))

        # get evaluation metrics
        results[direction] = eval_distance_labels(distance=-P_ij,
                                                  labels_i=labels_i,
                                                  labels_j=labels_j,
                                                  metrics=metrics,
                                                  predicted_labels_i=predicted_labels_i,
                                                  prefix=None)

        # then deal with the cost matrix
        predicted_labels_cost_i = {annot_name:
                                       {"knn": get_knn_classification(distance=C_ij,
                                                                      n_neighbors=5,
                                                                      labels_ref=labels_j[annot_name],
                                                                      keops=keops)}
                                   for annot_name in lbl_names}
        results[direction].update(
            eval_distance_labels(distance=C_ij,
                                 labels_i=labels_i,
                                 labels_j=labels_j,
                                 metrics=metrics,
                                 predicted_labels_i=predicted_labels_cost_i,
                                 prefix="cost_"))
    return results, plots


def get_eval_input(mtxs, labels, x_pair_indices, y_pair_indices, direction):
    def get_other_mod_order(n, pair_indices):
        # order of other modality when evaluating, put paired cells first
        all_indices = np.arange(n)
        non_paired = [i for i in all_indices if i not in pair_indices]
        new_order = np.concatenate((pair_indices, non_paired), axis=0).astype(int)
        return new_order

        return mtxs,
    if direction == "y2x":
        if len(x_pair_indices) == 0:  # No paired data
            matrices = mtxs
            labels_i = labels["x"]
            labels_j = labels["y"]
        else:
            y_order = get_other_mod_order(n=mtxs[0].shape[1], pair_indices=y_pair_indices)
            labels_i = {annot_name: lbls[x_pair_indices]
                        for annot_name, lbls in labels["x"].items()}
            labels_j = {annot_name: lbls[y_order]
                        for annot_name, lbls in labels["y"].items()}
            matrices = [mtx[x_pair_indices][:, y_order] for mtx in mtxs]
    elif direction == "x2y":
        if len(x_pair_indices) == 0:  # No paired data
            matrices = [mtx.T for mtx in mtxs]
            labels_i = labels["y"]
            labels_j = labels["x"]
        else:
            x_order = get_other_mod_order(n=mtxs[0].shape[0], pair_indices=x_pair_indices)
            labels_i = {annot_name: lbls[y_pair_indices]
                        for annot_name, lbls in labels["y"].items()}
            labels_j = {annot_name: lbls[x_order] for annot_name, lbls in
                        labels["x"].items()}
            matrices = [mtx.T[y_pair_indices][:, x_order] for mtx in mtxs]
    else:
        raise ValueError(f"direction must be x2y or y2x, got {direction}")
    return matrices, labels_i, labels_j


def subsample_eval(x_mask, y_mask, x_pairs_idx, y_pairs_idx, n_samples=None,
                   return_spl_idx=False):
    if n_samples is not None:
        # Assume you already have:
        # x_labels, y_labels: full data arrays
        # x_mask, y_mask: boolean masks over full arrays
        # x_pairs_idx, y_pairs_idx: indices into x_labels[x_mask] and y_labels[y_mask]
        # These define the existing aligned pairs.

        n_samples = min(n_samples, len(x_pairs_idx))

        # Step 1: Random sample pair indices
        np.random.seed(0)
        new_pair_idxs = np.random.choice(len(x_pairs_idx), size=n_samples,
                                         replace=False)

        # Step 2: Sample from x_pairs_idx and y_pairs_idx (indices into masked arrays)
        x_sampled_rel = x_pairs_idx[new_pair_idxs]  # relative to x_labels[x_mask]
        y_sampled_rel = y_pairs_idx[new_pair_idxs]  # relative to y_labels[y_mask]

        # Step 3: Get full array indices (absolute positions)
        paired_x_indices = np.flatnonzero(x_mask)
        paired_y_indices = np.flatnonzero(y_mask)

        x_sampled_abs = paired_x_indices[x_sampled_rel]
        y_sampled_abs = paired_y_indices[y_sampled_rel]

        # Step 4: Create new masks
        x_new_mask = np.zeros_like(x_mask, dtype=bool)
        x_new_mask[x_sampled_abs] = True

        y_new_mask = np.zeros_like(y_mask, dtype=bool)
        y_new_mask[y_sampled_abs] = True

        # Step 5: Build mapping from original indices → masked array positions
        # These will be your new `x_new_pairs_idxs` and `y_new_pairs_idxs`
        # i.e., indices into x_labels[x_new_mask] and y_labels[y_new_mask]

        # Get the new masked indices (sorted order of selected entries)
        x_new_indices = np.flatnonzero(x_new_mask)
        y_new_indices = np.flatnonzero(y_new_mask)

        # Build a mapping: absolute index → position in new masked array
        x_abs_to_new_idx = {idx: i for i, idx in enumerate(x_new_indices)}
        y_abs_to_new_idx = {idx: i for i, idx in enumerate(y_new_indices)}

        # Map sampled absolute indices to positions in x_labels[x_new_mask]
        x_new_pairs_idxs = np.array([x_abs_to_new_idx[idx] for idx in x_sampled_abs])
        y_new_pairs_idxs = np.array([y_abs_to_new_idx[idx] for idx in y_sampled_abs])
        x_spl_idx = new_pair_idxs
        y_spl_idx = new_pair_idxs
    else:
        x_new_mask = x_mask
        y_new_mask = y_mask
        x_new_pairs_idxs = x_pairs_idx
        y_new_pairs_idxs = y_pairs_idx
        x_spl_idx = np.arange(x_mask.sum())
        y_spl_idx = np.arange(y_mask.sum())
    if return_spl_idx:
        return (x_new_mask, y_new_mask, x_new_pairs_idxs, y_new_pairs_idxs, x_spl_idx,
                y_spl_idx)
    return x_new_mask, y_new_mask, x_new_pairs_idxs, y_new_pairs_idxs


def get_cost_plan_for_eval(iot_model, trainer, x_idx, y_idx, used_keops, is_train,
                           return_potentials=False):
    def get_cost_for_eval(cast_x_idx, cast_y_idx, use_prior):
        if use_prior:
            if used_keops:
                prior_x = trainer.prior_x[prior_key][cast_x_idx]
                prior_y = trainer.prior_y[prior_key][cast_y_idx]
                prior_cost = 1 - prior_x @ prior_y.T
                prior_cost /= prior_cost.mean()
            else:
                prior_cost = trainer.prior_cost[prior_key][cast_x_idx][:, cast_y_idx].cpu()
        else:
            prior_cost = None
        X = trainer.X_paired if is_train else trainer.X_unpaired
        Y = trainer.Y_paired if is_train else trainer.Y_unpaired
        return iot_model.get_full_cost(X_full=X[cast_x_idx],
                                       Y_full=Y[cast_y_idx],
                                       prior_cost=prior_cost)

    device = trainer.device
    prior_key = "train" if is_train else "test"
    if device != "cpu":
        if is_train:
            trainer.X_paired = trainer.X_paired.to("cpu")
            trainer.Y_paired = trainer.Y_paired.to("cpu")
        else:
            trainer.X_unpaired = trainer.X_unpaired.to("cpu")
            trainer.Y_unpaired = trainer.Y_unpaired.to("cpu")
        for param in iot_model.params:
            iot_model.params[param] = iot_model.params[param].to("cpu")
        if not used_keops and trainer.prior_cost is not None:
            trainer.prior_cost[prior_key] = trainer.prior_cost[prior_key].to("cpu")
    cast_x_idx = make_tensor(x_idx, device="cpu", float=False)
    cast_y_idx = make_tensor(y_idx, device="cpu", float=False)
    if is_train and iot_model.semi_discrete:
        # if semi-discrete, we need to use the full training cost to compute g from f
        cost = get_cost_for_eval(cast_x_idx=torch.arange(iot_model.n_p, dtype=int),
                                 cast_y_idx=torch.arange(iot_model.n_p, dtype=int),
                                 use_prior=trainer.prior_cost is not None)
    else:
        cost = get_cost_for_eval(cast_x_idx=cast_x_idx,
                                 cast_y_idx=cast_y_idx,
                                 use_prior=trainer.prior_cost is not None)
    f, g = (iot_model.get_potentials(cost=cost) if is_train
            else (trainer.test_f.cpu(), trainer.test_g.cpu()))
    n_x = len(f)
    n_y = len(g)
    f = f[cast_x_idx]
    g = g[cast_y_idx]
    if is_train and iot_model.semi_discrete:
        cost = cost[cast_x_idx][:, cast_y_idx]
    plan = iot_model.get_plan(cost=cost,
                              f=f,
                              g=g,
                              n_x=n_x,
                              n_y=n_y)
    plan = plan.numpy()
    cost = cost.numpy()
    f = f.numpy()
    g = g.numpy()
    if return_potentials:
        return plan, cost, f, g
    return plan, cost


def eval_plot_wrap(save_path, trainer, iot_model, x_paired_mask, y_paired_mask,
                   labels, x_test_pairs, y_test_pairs, lbl_names,
                   modalities, keops=False, n_samples=None, cell_type_order=None,
                   eval_train=True, plot_ctp_ub=False):
    results = dict()
    plots = dict()
    x_test_mask, y_test_mask, x_test_pair_idxs, y_test_pair_idxs, x_test_spl_idx, y_test_spl_idx = subsample_eval(
        x_mask=~x_paired_mask, y_mask=~y_paired_mask,
        x_pairs_idx=x_test_pairs, y_pairs_idx=y_test_pairs,
        n_samples=n_samples, return_spl_idx=True)

    used_keops = iot_model.use_keops
    keops = keops and used_keops
    if keops:
    # get test plan and cost
        f,g = trainer.test_f, trainer.test_g
        prior_cost = None if trainer.prior_cost is None else trainer.prior_cost["test"]
        test_cost = iot_model.get_full_cost(X_full=trainer.X_unpaired,
                                            Y_full=trainer.Y_unpaired,
                                            prior_cost=prior_cost)
        test_plan = iot_model.get_plan(cost=test_cost,
                                       f=f,
                                       g=g,
                                       n_x=len(f),
                                       n_y=len(g))
        f = f.cpu().numpy()
        g = g.cpu().numpy()
    else:
        iot_model.use_keops = False
        test_plan, test_cost, f, g = get_cost_plan_for_eval(iot_model=iot_model,
                                                            trainer=trainer,
                                                            x_idx=x_test_spl_idx,
                                                            y_idx=y_test_spl_idx,
                                                            used_keops=used_keops,
                                                            return_potentials=True,
                                                            is_train=False)

        np.save(os.path.join(save_path, f"test_cost.npy"), test_cost)
        np.save(os.path.join(save_path, f"test_plan.npy"), test_plan)
    # before eval, save outputs
    A = iot_model.get_A().cpu().numpy()
    np.save(os.path.join(save_path, "A.npy"), A)
    np.save(os.path.join(save_path, "potential_f.npy"), f)
    np.save(os.path.join(save_path, "potential_g.npy"), g)


    test_labels = {"x": {annot_name: annot[~x_paired_mask][x_test_spl_idx]
                         for annot_name, annot in labels["x"].items()},
                   "y": {annot_name: annot[~y_paired_mask][y_test_spl_idx]
                         for annot_name, annot in labels["y"].items()}}
    results["test"], plots_test = get_split_metric_plots(
        save_path=save_path, plan=test_plan, cost=test_cost, labels=test_labels,
        lbl_names=lbl_names, plot_ctp=True, prefix="test", cell_type_order=cell_type_order,
        x_pair_idx=x_test_pair_idxs, y_pair_idx=y_test_pair_idxs, keops=keops,
        device=trainer.device)
    plots.update(plots_test)
    if eval_train:
        x_train_mask, y_train_mask, x_train_pair_idxs, y_train_pair_idxs, x_tr_spl_idx, y_tr_spl_idx = subsample_eval(
            x_mask=x_paired_mask, y_mask=y_paired_mask,
            x_pairs_idx=np.arange(x_paired_mask.sum()),
            y_pairs_idx=np.arange(x_paired_mask.sum()),
            n_samples=10000, # always subsample for train split evaluation
            return_spl_idx=True)
        # get train plan and cost
        train_plan, train_cost = get_cost_plan_for_eval(iot_model=iot_model,
                                                        trainer=trainer,
                                                        x_idx=x_tr_spl_idx,
                                                        y_idx=y_tr_spl_idx,
                                                        used_keops=used_keops,
                                                        is_train=True)

        train_labels = {"x": {annot_name: annot[x_paired_mask][x_tr_spl_idx]
                              for annot_name, annot in labels["x"].items()},
                        "y": {annot_name: annot[y_paired_mask][y_tr_spl_idx]
                              for annot_name, annot in labels["y"].items()}}
        results["train"], plots_train = get_split_metric_plots(
            save_path=save_path, plan=train_plan, cost=train_cost,
            labels=train_labels, lbl_names=lbl_names,
            plot_ctp=False, prefix="train", cell_type_order=cell_type_order,
            x_pair_idx=x_train_pair_idxs, y_pair_idx=y_train_pair_idxs,
            device=trainer.device)
        plots.update(plots_train)
    if plot_ctp_ub:
        for annot_name in lbl_names:
            plots[f"Plan marginal discrepancy {annot_name}"] = (
                plot_plan_ctp_ub(P_ij=test_plan, labels_i=test_labels["x"][annot_name],
                                 labels_j=test_labels["y"][annot_name],
                                 ctp_order=cell_type_order, modalities=modalities,
                                 save_path=os.path.join(save_path,
                                                        f"Full_marginal_"
                                                        f"discrepancy.png"))
        )
    pickle.dump(results, open(os.path.join(save_path, f"results.pkl"),
                              "wb"))
    log_metrics(results=results, plots=plots)


def baseline_wrap(baseline, run_cfg, split_name: int, save_path: str, data_path: str,
                  cluster_name: str, seed: int):
    # init wandb
    wandb_run = wandb_init_wrap(run_cfg=flatten(run_cfg, reducer="dot"),
                        job_type=f"run_{baseline}", split_name=split_name,
                        save_path=Path(save_path), cluster_name=cluster_name,
                        baseline_name=baseline, n_levels=3, seed=seed)

    # load data
    (mdata,
     modalities,
     x_train_mask,
     y_train_mask,
     labels,
     x_test_pairs,
     y_test_pairs) = extract_split_data(data_path=data_path,
                                        lbl_names=run_cfg.eval.lbl_names)

    for mod in mdata.mod:
        # in case you're loading preprocessed data
        if "counts" in mdata.mod[mod].layers:
            mdata.mod[mod].X = mdata.mod[mod].layers["counts"].copy()

    # Run Seurat
    if baseline == "seurat":
        baseline_runner = SeuratRunner(save_dir=save_path,
                                       x_pair_mask=x_train_mask,
                                       y_pair_mask=y_train_mask,
                                       seed=seed,
                                       rm_data=True)
    elif baseline == "scconfluence":
        from benchmark.baselines.scconfluence import ScConfluenceRunner

        baseline_runner = ScConfluenceRunner(save_dir=save_path,
                                             x_pair_mask=x_train_mask,
                                             y_pair_mask=y_train_mask,
                                             seed=seed,
                                             wandb_run=wandb_run,
                                             rm_data=True,
                                             gene_prot_names=run_cfg.gene_prot_names
                                             if "gene_prot_names" in run_cfg else None)
    elif baseline == "scmomat":
        baseline_runner = ScMoMaTRunner(save_dir=save_path,
                                        x_pair_mask=x_train_mask,
                                        y_pair_mask=y_train_mask,
                                        seed=seed,
                                        wandb_run=wandb_run,
                                        rm_data=True,
                                        gene_prot_names=run_cfg.gene_prot_names
                                        if "gene_prot_names" in run_cfg else None,
                                        params=run_cfg.scmomat
                                        if "scmomat" in run_cfg else None)
    elif baseline == "multivi":
        baseline_runner = MultiVIRunner(save_dir=save_path,
                                        x_pair_mask=x_train_mask,
                                        y_pair_mask=y_train_mask,
                                        seed=seed,
                                        wandb_run=wandb_run,
                                        rm_data=True,
                                        params=run_cfg.multivi
                                        if "multivi" in run_cfg else None)
    else:
        baseline_runner = MidasRunner(save_dir=save_path,
                                      x_pair_mask=x_train_mask,
                                      y_pair_mask=y_train_mask,
                                      seed=seed,
                                      wandb_run=wandb_run,
                                      rm_data=True)
    baseline_runner.preprocess_write(mdata)
    baseline_runner.run()
    print("Finished running baseline method. Now evaluating")
    # Evaluate baseline
    baseline_eval_cfg = dict(run_cfg.eval)
    baseline_eval_cfg.pop("keops", None)
    baseline_eval_cfg.pop("eval_train", None)
    eval_baseline_wrap(save_path=save_path, custom_ctp_pred=(baseline == "seurat"),
                       second_modality=modalities[1], labels=labels,
                       x_test_pairs=x_test_pairs,
                       y_test_pairs=y_test_pairs, x_paired_mask=x_train_mask,
                       y_paired_mask=y_train_mask, **baseline_eval_cfg)


def eval_baseline_wrap(save_path, second_modality, custom_ctp_pred,
                       labels, x_test_pairs, y_test_pairs, x_paired_mask,
                       y_paired_mask, n_samples=None, cell_type_order=None,
                       plot_ctp_ub=False, lbl_names=None):
    x_test_mask, y_test_mask, x_test_pairs, y_test_pairs, x_spl_idx, y_spl_idx = (
        subsample_eval(
        x_mask=~x_paired_mask, y_mask=~y_paired_mask,
        x_pairs_idx=x_test_pairs, y_pairs_idx=y_test_pairs,
        n_samples=n_samples, return_spl_idx=True))
    metrics = ["accuracy"]
    if len(x_test_pairs) > 0:
        metrics += ["foscttm", "ctp_foscttm"]
    labels = {"x": {annot_name: annot[~x_paired_mask][x_spl_idx]
                    for annot_name, annot in labels["x"].items()},
              "y": {annot_name: annot[~y_paired_mask][y_spl_idx]
                    for annot_name, annot in labels["y"].items()}}

    # load embeddings and predicted labels
    embeddings_x = pd.read_csv(os.path.join(save_path,
                                            "latents_mod1.csv"),
                               index_col=0).iloc[x_spl_idx]
    embeddings_y = pd.read_csv(os.path.join(save_path,
                                            "latents_mod2.csv"),
                               index_col=0).iloc[y_spl_idx]
    # compute distances between embeddings
    # not implemented but could use keops here
    distance = cdist(embeddings_x.values,
                     embeddings_y.values, metric="euclidean")

    results = {"x2y": {}, "y2x": {}}
    plots = dict()
    for direction in ["x2y", "y2x"]:
        [D_ij], labels_i, labels_j = get_eval_input(mtxs=[distance],
                                                    labels=labels,
                                                    x_pair_indices=x_test_pairs,
                                                    y_pair_indices=y_test_pairs,
                                                    direction=direction)
        predicted_labels_i = {annot_name:
                                  {"knn_": get_knn_classification(
                                      distance=D_ij,
                                      n_neighbors=5,
                                      labels_ref=annot,
                                      keops=False)}
            for annot_name, annot in labels_j.items()}
        if custom_ctp_pred:
            spl_idx = y_spl_idx if direction == "x2y" else x_spl_idx
            seurat_pred_labels = pd.read_csv(os.path.join(save_path,
                                                          f"ctp_preds_{direction}.csv"),
                                           index_col=0).T.iloc[spl_idx]
            ctypes = np.array(seurat_pred_labels.columns)
            pred_idx = np.argmax(seurat_pred_labels.values, axis=1)
            seurat_pred_labels = ctypes[pred_idx]
            pair_indices = y_test_pairs if direction == "x2y" else x_test_pairs
            if len(pair_indices) > 0:
                seurat_pred_labels = seurat_pred_labels[pair_indices]
            # hardcoded here for cell type only
            predicted_labels_i["celltype"][""] = seurat_pred_labels

        # plot confusion matrix only for test
        for annot_name, pred_dict in predicted_labels_i.items():
            for pred_name, pred_labels in pred_dict.items():
                plot_name = f"test_{direction}_{pred_name}confusion"
                plots[plot_name] = (
                    plot_confusion_mtx(true_labels=labels_i[annot_name],
                                       predicted_labels=pred_labels,
                                       ctp_order=cell_type_order[annot_name],
                                       save_path=os.path.join(save_path,
                                                              f"{plot_name}.png")))

        # get evaluation metrics
        results[direction].update(eval_distance_labels(distance=D_ij,
                                                       labels_i=labels_i,
                                                       labels_j=labels_j,
                                                       metrics=metrics,
                                                       predicted_labels_i=predicted_labels_i,
                                                       prefix=None))

    # Umap plots
    modality_labels = np.array(["rna"] * len(embeddings_x) +
                               [second_modality] * len(embeddings_y))

    concat_embeddings = np.concatenate([embeddings_x.values, embeddings_y.values],
                                       axis=0)
    embeddings_adata = anndata.AnnData(X=concat_embeddings,
                                       obs=pd.DataFrame({"modality": modality_labels}))
    sc.pp.neighbors(embeddings_adata, use_rep="X", n_neighbors=15)
    sc.tl.umap(embeddings_adata, min_dist=0.2)
    for annot_name in labels["x"].keys():
        x_labels = labels["x"][annot_name]
        y_labels = labels["y"][annot_name]
        concat_ctp_labels = np.concatenate([x_labels, y_labels], axis=0)
        embeddings_adata.obs[annot_name] = concat_ctp_labels
        plots[f"Embeddings UMAP {annot_name}"] = sc.pl.umap(embeddings_adata,
                                                            color=["modality", annot_name],
                                                            return_fig=True,
                                                            show=False,
                                                            alpha=0.5)
        plots[f"Embeddings UMAP {annot_name}"].savefig(os.path.join(save_path,
                                                       f"umap.png"))

        # Plot distance matrix
        x_ctp_order = get_ctp_order(ctp_order=cell_type_order[annot_name],
                                    labels=x_labels)
        y_ctp_order = get_ctp_order(ctp_order=cell_type_order[annot_name],
                                    labels=y_labels)
        plots[f"Ctp {annot_name} distance"] = (
            plot_ctype_dist_mtx(heat_mtx=-distance, celltypes=x_labels,
                                ctypes_ordered=x_ctp_order,
                                celltypes_2=y_labels,
                                ctypes_ordered_2=y_ctp_order,
                                reduction="median", cbar_label="Median -distance",
                                save_path=os.path.join(save_path,
                                                       f"{annot_name}_distance.png")))
    # log metrics
    results = {"test": results}
    log_metrics(results=results, plots=plots)
    pickle.dump(results, open(os.path.join(save_path, f"results.pkl"),
                              "wb"))


def log_metrics(results, plots, log_sorted_foscttm=False):
    metric_names = list(results["test"]["x2y"].keys())
    for prefix, rez_dic in results.items():
        for metric in metric_names:
            if "sorted" not in metric:
                for direction in ["x2y", "y2x"]:
                    wandb.summary.update({f"{prefix}_{direction}_{metric}":
                                              rez_dic[direction][metric]})
                wandb.summary.update({f"{prefix}_{metric}":
                                      np.mean([rez_dic["x2y"][metric],
                                               rez_dic["y2x"][metric]])})

    # log foscttm curve
    if log_sorted_foscttm:
        n_cells = len(results["test"]["x2y"]["sorted_foscttm"])
        for direction in ["x2y", "y2x"]:
            data = [[x, y] for (x, y) in zip(np.arange(n_cells),
                                             results["test"][direction]["sorted_foscttm"])]
            table = wandb.Table(data=data, columns=["Cells", "FOSCTTM"])
            wandb.log(
                {
                    f"test_sorted_foscttm_{direction}": wandb.plot.line(
                        table, "Cells", "FOSCTTM",
                        title=f"{direction} Sorted FOSCTTM on test set"
                    )
                }
            )
    for plot_name, plot in plots.items():
        wandb.log({plot_name: wandb.Image(plot)})
    wandb.finish()


def post_clean_wrap(root_path, run_jobs_dict, split_data_dict, rm_data, save_split,
                    rm_plan, rm_A, rm_cost, rm_feature_names, rm_baseline_outputs,
                    rm_potentials):
    for split, data_path in split_data_dict.items():
        if save_split:
            mdata = mu.read(data_path)
            split_mask = mdata.obs["paired_mask"]
            split_mask.to_csv(os.path.join(root_path,f"{split}_paired_mask.csv"))

        if rm_data:
            try:
                os.remove(data_path)
            except FileNotFoundError:
                print(f"Data file not found at {data_path}")
                return
        for save_path, job in run_jobs_dict.items():
            run_dir = Path(save_path).parts[-3]
            if run_dir not in ["run_seurat", "run_midas", "run_scconfluence",
                               "run_scmomat", "run_multivi"]:
                slurm_run_logs_dir = Path(save_path).parent.parent.parent / "iot_slurm_logs"
                if rm_plan:
                    try:
                        os.remove(os.path.join(save_path, "test_plan.npy"))
                    except FileNotFoundError:
                        print(f"Plan file not found at {save_path}")
                if rm_A:
                    try:
                        os.remove(os.path.join(save_path, "A.npy"))
                    except FileNotFoundError:
                        print(f"Feature interaction A file not found at {save_path}")
                if rm_potentials:
                    try:
                        os.remove(os.path.join(save_path, "potential_f.npy"))
                        os.remove(os.path.join(save_path, "potential_g.npy"))
                    except FileNotFoundError:
                        print(f"Potential files not found at {save_path}")
                if rm_cost:
                    try:
                        os.remove(os.path.join(save_path, "test_cost.npy"))
                    except FileNotFoundError:
                        print(f"Cost file not found at {save_path}")
                if rm_feature_names:
                    try:
                        os.remove(os.path.join(save_path, "feature_names.pkl"))
                    except FileNotFoundError:
                        print(f"Feature_names file not found at {save_path}")
            else:
                baseline = run_dir.split("_")[-1]
                slurm_run_logs_dir = Path(
                    save_path).parent.parent.parent / f"{baseline}_slurm_logs"
                if rm_baseline_outputs:
                    rm_files = ["latents_mod1.csv", "latents_mod2.csv"]
                    if baseline == "seurat":
                        rm_files.append("ctp_preds_x2y.csv")
                        rm_files.append("ctp_preds_y2x.csv")
                    for file in rm_files:
                        try:
                            os.remove(os.path.join(save_path, file))
                        except FileNotFoundError:
                            print(f"output file {file} not found at {save_path}")
            os.mkdir(os.path.join(save_path, "slurm_logs"))
            for file in os.listdir(slurm_run_logs_dir):
                if file.startswith(job.job_id):
                    # copy file to save_path in a slurm dir
                    try:
                        shutil.copy(os.path.join(slurm_run_logs_dir, file),
                                    os.path.join(save_path, "slurm_logs"))
                    except:
                        print(f"Slurm log file {file} could not be copied "
                              f"to {save_path}")


