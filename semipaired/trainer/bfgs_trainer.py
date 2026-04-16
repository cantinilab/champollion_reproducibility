from torchmin import minimize

from semipaired.trainer.base_trainer import Base_trainer

# deprecated, should not work with sinkhorn updates as f, g are still optim variables
class Bfgs_trainer(Base_trainer):
    def __init__(self, X_full, Y_full, x_pair_mask, y_pair_mask, prior_data=None,
                 max_iter=2000, sink_tol=1e-9, **optim_kwargs):
        super().__init__(X_full=X_full, Y_full=Y_full, x_pair_mask=x_pair_mask,
                         y_pair_mask=y_pair_mask, prior_data=prior_data,
                         sink_tol=sink_tol, max_iter=max_iter, **optim_kwargs)

    def fit(self, iot_model):
        initial_params = iot_model.get_init_tensorparams()
        fun = lambda tensor_p: (
                iot_model.iot_loss(X_full=self.X_full,
                                   Y_full=self.Y_full,
                                   X_paired=self.X_paired,
                                   Y_paired=self.Y_paired,
                                   prior_cost=self.prior_cost,
                                   return_marginal=False,
                                   tensor_p=tensor_p) +
                iot_model.regularization_loss(tensor_p=tensor_p))

        res = minimize(
            fun, initial_params,
            method='l-bfgs',
            max_iter=self.max_iter, disp=False, **self.optim_kwargs)
        fitted_params = res.x

        # Update param attributes in class
        iot_model.manually_update_params(fitted_params)
