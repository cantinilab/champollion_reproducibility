from abc import abstractmethod

import torch
import wandb

class Base_trainer:
    def __init__(self, X_full, Y_full, x_pair_mask, y_pair_mask, prior_data=None,
                 max_iter=2000, sink_tol=1e-9, log_n_steps=10, **optim_kwargs):
        r"""
        :param X_full: all the data from the fist modality, of shape (n_x, d_x)
        :param Y_full: all the data from the second modality, of shape (n_y, d_y)
        :param pair_mask: mask indicating which data points are paired
        :param prior_cost: prior cost matrix
        :param max_iter: maximum number of iterations
        :param sink_tol: tolerance threshold for the check on the marginals of the plan
        :param log_n_steps: log the loss every n steps
        :param optim_kwargs: additional arguments for the optimizer
        """
        self.X_unpaired = X_full[~x_pair_mask]
        self.Y_unpaired = Y_full[~y_pair_mask]
        self.X_paired = X_full[x_pair_mask]
        self.Y_paired = Y_full[y_pair_mask]
        if prior_data is not None:
            self.prior_cost = {kind: prior_data[kind]["cost"]
                               for kind in ["train", "test"]}
            self.prior_x = {kind: prior_data[kind]["x"]
                            for kind in ["train", "test"]}
            self.prior_y = {kind: prior_data[kind]["y"]
                            for kind in ["train", "test"]}
        else:
            self.prior_cost = None
        self.device = X_full.device

        self.max_iter = max_iter
        self.sink_tol = sink_tol
        self.optim_kwargs = optim_kwargs
        self.log_n_steps = log_n_steps

    @abstractmethod
    def fit(self, iot_model):
        r"""
        Fit the model
        :param iot_model:
        :return:
        """
        pass
