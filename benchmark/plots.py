import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_full_dist_mtx(heat_mtx, celltypes, ctypes_ordered, celltypes_2,
                       ctypes_ordered_2, save_path=None, figsize=(10, 10),
                       line_color="red"):
    ctp_idxes = []
    for ctype in ctypes_ordered:
        ctp_idxes.append(np.nonzero(celltypes == ctype)[0])
    reorder = np.concatenate(ctp_idxes)
    pos = [-0.5] + list(np.cumsum([len(idxes) for idxes in ctp_idxes]) - 0.5)
    first_idx_ctypes = pos[:-1]
    if celltypes_2 is None:
        reorder_2 = reorder.copy()
        pos_2 = pos.copy()
        first_idx_ctypes_2 = first_idx_ctypes.copy()
    else:
        ctp_idxes_2 = []
        for ctype in ctypes_ordered_2:
            ctp_idxes_2.append(np.nonzero(celltypes_2 == ctype)[0])
        reorder_2 = np.concatenate(ctp_idxes_2)
        pos_2 = [-0.5] + list(np.cumsum([len(idxes) for idxes in ctp_idxes_2]) - 0.5)
        first_idx_ctypes_2 = pos_2[:-1]
    fig = plt.figure(figsize=figsize)
    plt.imshow(heat_mtx[reorder, :][:, reorder_2])
    plt.hlines(first_idx_ctypes, -0.5, heat_mtx.shape[1] - 0.5, line_color,
               linewidths=0.8)
    plt.vlines(first_idx_ctypes_2, -0.5, heat_mtx.shape[0] - 0.5, line_color,
               linewidths=0.8)
    plt.xticks([(pos_2[k] + pos_2[k + 1]) / 2 for k in range(len(pos_2) - 1)],
               ctypes_ordered_2, rotation=45)
    plt.yticks([(pos[k] + pos[k + 1]) / 2 for k in range(len(pos) - 1)],
               ctypes_ordered, rotation=45)
    if save_path is not None:
        fig.savefig(save_path)
        plt.close("all")
        return fig
    else:
        plt.show()


def get_aggreg_matrix(heat_mtx, celltypes, ctypes_ordered, celltypes_2,
                      ctypes_ordered_2, reduction="median"):
    ctp_idxes = []
    for ctype in ctypes_ordered:
        ctp_idxes.append(np.nonzero(celltypes == ctype)[0])

    if celltypes_2 is None:
        ctp_idxes_2 = ctp_idxes.copy()
        ctypes_ordered_2 = ctypes_ordered.copy()
    else:
        ctp_idxes_2 = []
        for ctype in ctypes_ordered_2:
            ctp_idxes_2.append(np.nonzero(celltypes_2 == ctype)[0])

    ctype_dist = np.zeros((len(ctp_idxes), len(ctp_idxes_2)))
    for i, idxs_1 in enumerate(ctp_idxes):
        for k, idxs_2 in enumerate(ctp_idxes_2):
            if reduction == "sum":
                ctype_dist[i, k] = (np.nansum(heat_mtx[idxs_1, :][:, idxs_2]) /
                                    min(len(idxs_1), len(idxs_2)))
            else:
                ctype_dist[i, k] = np.nanmedian(heat_mtx[idxs_1, :][:, idxs_2])
    return ctype_dist, ctypes_ordered, ctypes_ordered_2


def plot_ctype_dist_mtx(heat_mtx, celltypes, ctypes_ordered, celltypes_2,
                        ctypes_ordered_2, cbar_label=None, save_path=None,
                        reduction="median", figsize=(6, 6), x_rotation=45, x_ha="right"):
    ctype_dist, ctypes_ordered, ctypes_ordered_2 = get_aggreg_matrix(
        heat_mtx=heat_mtx, celltypes=celltypes, ctypes_ordered=ctypes_ordered,
        celltypes_2=celltypes_2, ctypes_ordered_2=ctypes_ordered_2, reduction=reduction
    )
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(ctype_dist)
    ax.set_xticks(np.arange(len(ctypes_ordered_2)), ctypes_ordered_2, rotation=x_rotation,
                  ha=x_ha)
    ax.set_yticks(np.arange(len(ctypes_ordered)), ctypes_ordered, rotation=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, location="right")
    if cbar_label is not None:
        cbar.set_label(cbar_label)
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close("all")
        return fig
    else:
        plt.show()


def plot_confusion_mtx(true_labels, predicted_labels, ctp_order, save_path=None):
    """
    Plots a confusion matrix heatmap with rows and columns ordered according to ctp_order.
    Only includes labels present in true_labels (rows) and predicted_labels (columns).

    Parameters:
        true_labels (array-like): Array of ground truth labels.
        predicted_labels (array-like): Array of predicted labels.
        ctp_order (list): List defining the desired order of labels. Might be None.
        save_path (str): Path to save the figure. If None, the figure is displayed.
    """
    # Identify the subset of ctp_order that appears in true_labels and predicted_labels
    present_true_labels = set(true_labels)
    present_pred_labels = set(predicted_labels)

    present_labels = list(present_true_labels.union(present_pred_labels))
    if ctp_order is None:
        ctp_order = present_labels
    filtered_labels = [label for label in ctp_order if label in present_labels]

    # Compute confusion matrix with only relevant labels
    cm = confusion_matrix(true_labels, predicted_labels, labels=filtered_labels)

    # remove all-zero rows and columns
    non_zero_rows = (cm.sum(axis=1) > 0)
    non_zero_cols = (cm.sum(axis=0) > 0)
    cm = cm[non_zero_rows][:, non_zero_cols]
    row_labels = np.array(filtered_labels)[non_zero_rows]
    col_labels = np.array(filtered_labels)[non_zero_cols]

    # Create figure and plot heatmap without color bar
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=col_labels,
                yticklabels=row_labels, ax=ax,
                cbar=False)  # cbar=False removes the color legend

    # Rotate axis labels for better readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=45, ha="right")

    # Labels and title
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14)

    # Ensure labels don't get cut off
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path)
        plt.close("all")
        return fig
    else:
        plt.show()


def plot_plan_ctp_ub(P_ij, labels_i, labels_j, ctp_order, modalities,
                              save_path=None):
    def get_marginal_ctp_ub(marginal, labels):
        results = dict()
        n = len(marginal)
        for ctp in np.unique(labels):
            expected_mass = (labels == ctp).mean()
            m_discarded = np.maximum(0, (1/n) - marginal[labels == ctp]).sum()
            m_created = np.maximum(0, marginal[labels == ctp] - (1/n)).sum()
            results[ctp] = {"frac_discarded": m_discarded / expected_mass,
                            "frac_created": m_created / expected_mass}
        return results

    def plot_one_marginal(ax, res_marginal, ctp_order, width, title, legend):
        ctps = [ctp for ctp in ctp_order if ctp in res_marginal]
        discarded = [res_marginal[ct]['frac_discarded']
                     for ct in ctp_order
                     if ct in ctps]
        created = [res_marginal[ct]['frac_created']
                     for ct in ctp_order
                     if ct in ctps]

        x = np.arange(len(res_marginal))

        ax.bar(x - width / 2, discarded, width=width, label='Discarded',
               color='red', alpha=0.7)
        ax.bar(x + width / 2, created, width=width, label='Created',
               color='blue', alpha=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels(ctps, rotation=45, ha="right")
        ax.set_ylabel("Fraction of Mass")
        ax.set_title(title)
        if legend:
            ax.legend()

    res_marginal_i = get_marginal_ctp_ub(P_ij.sum(axis=1), labels_i)
    res_marginal_j = get_marginal_ctp_ub(P_ij.sum(axis=0), labels_j)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    width = 0.4  # Bar width

    # --- Left subplot: Row marginal discrepancies ---
    plot_one_marginal(ax=axes[0], res_marginal=res_marginal_i, ctp_order=ctp_order,
                      width=width, title=modalities[0], legend=True)
    # --- Right subplot: Column marginal discrepancies ---
    plot_one_marginal(ax=axes[1], res_marginal=res_marginal_j, ctp_order=ctp_order,
                      width=width, title=modalities[1], legend=False)

    # --- Overall figure adjustments ---
    fig.suptitle("Marginal Mass Discrepancies")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path)
        plt.close("all")
        return fig
    else:
        plt.show()



def plot_results(results, plotted_methods, colors=None, save_path=None):
    if colors is None:
        use_colors = {meth: None for meth in plotted_methods}
    else:
        use_colors = colors
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for meth in plotted_methods:
        ax[0].plot(results[meth]["sorted_foscttm"], label=meth, c=use_colors[meth])
    ax[0].set_ylabel("FOSCTTM")
    ax[0].set_xlabel("Samples")
    ax[0].set_ylim(0., 1.)
    ax[0].legend()

    accuracies = [results[meth]["acc"] for meth in plotted_methods]
    if colors is None:
        ax[1].bar(np.arange(len(plotted_methods)), accuracies,
                  tick_label=plotted_methods)
    else:
        ax[1].bar(np.arange(len(plotted_methods)), accuracies,
                  tick_label=plotted_methods,
                  color=[use_colors[meth] for meth in plotted_methods])
    ax[1].set_ylabel("Cell type accuracy")
    ax[1].set_xticklabels(ax[1].get_xticklabels(), rotation=45, ha="right")
    if save_path is not None:
        plt.savefig(save_path)
    else:
        plt.show()
