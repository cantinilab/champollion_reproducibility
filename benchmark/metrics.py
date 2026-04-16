import numpy as np


ALLOWED_METRICS = ["accuracy", "foscttm", "ctp_foscttm"]


def get_foscttm(
    dist: np.ndarray
) -> tuple[float, np.ndarray]:
    """
    Here only compute the foscttm for the rows, the other axis is computed in another
    evaluation call. We assume that the true pairing of each cell is on the diagonal
    :param dist: dissimilarity matrix of size n_x * n_y
    :return: the average foscttm score for rows and the sorted scores (of size n_x)
    """
    foscttm = (dist < np.expand_dims(np.diag(dist), axis=1)).mean(axis=1)
    return (np.mean(foscttm).round(4),
            np.sort(foscttm))


def get_acc(predicted_labels, true_labels):
    unique_labels = np.unique(true_labels)
    bin_error = predicted_labels == true_labels
    acc = np.mean(bin_error)
    balanced_acc = np.mean([bin_error[true_labels == ctp].mean()
                            for ctp in unique_labels])
    return acc, balanced_acc


def eval_distance_labels(distance, labels_i, labels_j, metrics, predicted_labels_i=None,
                         prefix=None):
    results = {}
    if prefix is None:
        prefix = ""
    else:
        prefix = f"{prefix}_"
    for name in metrics:
        if name not in ALLOWED_METRICS:
            raise ValueError(f"Metric {name} not in allowed metrics: {ALLOWED_METRICS}")
        if name == "accuracy":
            for annot_name, pred_dict in predicted_labels_i.items():
                for pred_name, pred_labels in pred_dict.items():
                    (results[f"{prefix}{pred_name}acc_{annot_name}"],
                     results[f"{prefix}{pred_name}bal_acc_{annot_name}"]) = get_acc(
                        predicted_labels=pred_labels, true_labels=labels_i[annot_name])
        elif name == "foscttm":
            results[f"{prefix}foscttm"], results[f"{prefix}sorted_foscttm"] = (
                get_foscttm(dist=distance))
        elif name == "ctp_foscttm":
            # for each cell only compare to cells from the same ctp
            # this works only because we assume that if a cell is in the right celltype,
            # then its pair is present in the dataset
            for annot_name in predicted_labels_i:
                ctp_foscttms = []
                for ctp in np.unique(labels_i[annot_name]):
                    mask_i = labels_i[annot_name] == ctp
                    mask_j = labels_j[annot_name] == ctp
                    ctp_foscttms.append(get_foscttm(dist=distance[mask_i][:, mask_j])[1])
                results[f"{prefix}{annot_name}_foscttm_"] = np.mean(np.concatenate(ctp_foscttms,
                                                                         axis=0))
    return results
