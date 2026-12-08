import torch
import wandb
from tqdm import tqdm
import math
from numbers import Real

from semipaired.trainer.base_trainer import Base_trainer
from semipaired.iot_model.base_iot_model import c_transf_potential

class Adam_full_trainer(Base_trainer):
    def __init__(self, X_full, Y_full, x_pair_mask, y_pair_mask, prior_data=None,
                 max_iter=2000, log_n_steps=10, sink_tol=1e-9,
                 monitor_gradient_norm=None, gradient_norm_tol=1e-3, n_iter_sink=1,
                 wandb_log=True, **optim_kwargs):
        super().__init__(X_full=X_full, Y_full=Y_full, x_pair_mask=x_pair_mask,
                         y_pair_mask=y_pair_mask, prior_data=prior_data,
                         max_iter=max_iter, sink_tol=sink_tol, log_n_steps=log_n_steps,
                         **optim_kwargs)
        self.wandb_log = wandb_log
        self.logs = dict()
        self.n_iter_sink = n_iter_sink
        self.monitor_gradient_norm = monitor_gradient_norm
        self.gradient_norm_tol = gradient_norm_tol
        self.train_mode = True

    def log(self, name, value):
        prefix = "train" if self.train_mode else "test"
        if self.wandb_log:
            wandb.log({f"{prefix}_{name}": value})
        else:
            print(f"{prefix}_{name}: {value}")
            if f"{prefix}_{name}" not in self.logs:
                self.logs[f"{prefix}_{name}"] = []
            self.logs[f"{prefix}_{name}"].append(value)

    def summary_update(self, name, value):
        prefix = "train" if self.train_mode else "test"
        if self.wandb_log:
            wandb.summary.update({f"{prefix}_{name}": value})
        else:
            print(f"{prefix}_{name}: {value}")

    def log_plan_marginal_mass(self, marginal_x, balanced, f=None, rho=None):
        weights_x = torch.ones_like(marginal_x) / len(marginal_x)
        # in UOT we compare the plan's marginal to the dampened true marginal
        with torch.no_grad():
            dampener_x = 1. if balanced else (
                        -f / rho).exp()
            err_x = torch.linalg.norm((weights_x * dampener_x) - marginal_x,
                                      ord=1).item()
        self.log(name="err_x", value=err_x)
        plan_mass = marginal_x.sum().item()
        self.log(name="plan_mass", value=plan_mass)
        return plan_mass, err_x


    def fit(self, iot_model):
        optimizer = torch.optim.Adam(iot_model.get_optim_params(),
                                     **self.optim_kwargs)
        prior_cost = None if self.prior_cost is None else self.prior_cost["train"]
        for i in tqdm(range(self.max_iter)):
            optimizer.zero_grad()
            reg_loss = iot_model.regularization_loss()
            log_flag = i % self.log_n_steps == 0
            loss_dict = iot_model.iot_loss(X_full=self.X_paired,
                                           Y_full=self.Y_paired,
                                           X_paired=self.X_paired,
                                           Y_paired=self.Y_paired,
                                           prior_cost=prior_cost,
                                           return_marginal=log_flag,
                                           n_iter_sink=self.n_iter_sink)
            loss = loss_dict["obj_loss"] + reg_loss
            loss.backward()
            optimizer.step()
            if log_flag:
                self.log(name="total_loss", value=loss.item())
                self.log(name="obj_loss", value=loss_dict["obj_loss"].item())
                self.log(name="reg_loss", value=reg_loss.item())
                self.log(name="trace_term", value=loss_dict["trace_term"]) # already used item
                marginal_x = loss_dict["marginal_x"]
                _, err_x = self.log_plan_marginal_mass(marginal_x=marginal_x,
                                                       balanced=True)

                conv_flag = err_x < self.sink_tol
                if self.monitor_gradient_norm:
                    gradient_norm = torch.linalg.norm(
                        torch.cat([p.grad.flatten()
                                   for p in iot_model.get_optim_params()]),
                        ord=2).item()
                    self.log(name="gradient_norm", value=gradient_norm)
                    if self.gradient_norm_tol is not None:
                        grad_threshold = max(self.gradient_norm_tol,
                                             self.gradient_norm_tol * iot_model.gamma)
                        grad_norm_conv = gradient_norm < grad_threshold
                        conv_flag = conv_flag and grad_norm_conv

                # Early stopping
                if conv_flag:
                    print(f"Converged after {i + 1} iterations")
                    self.summary_update(name="n_iterations", value=i + 1)
                    break
        if not conv_flag:
            print("Training reached max_iter")

        # Log characteristics of the final plan (there might be an optim.step() since
        # the last logging
        cost = iot_model.get_full_cost(X_full=self.X_paired,
                                       Y_full=self.Y_paired,
                                       prior_cost=prior_cost)
        plan = iot_model.get_plan(cost=cost)
        plan_mass, _ = self.log_plan_marginal_mass(marginal_x=plan.sum(dim=1),
                                                   balanced=True)
        # Log l1 norm of A
        A_norm = (iot_model.get_A().norm(p=1)).item()
        self.summary_update(name="A_final_norm", value=A_norm)

        # logging entropy (add epsilon to avoid nans)
        plan_entropy = - (plan * (plan + 1e-12).log()).sum(dim=1).sum()  # in case keops
        # divide this over the maximum possible entropy given the mass of the plan
        max_entropy = - plan_mass * torch.log(torch.tensor([
            plan_mass / (plan.shape[0] * plan.shape[1])
        ], device=self.device))
        plan_entropy_ratio = plan_entropy / max_entropy
        self.summary_update(name="plan_entropy_ratio", value=plan_entropy_ratio)
        self.train_mode = False
        iot_model.eval()

    def predict(self, iot_model, tau=1., max_iter_sink=1000, log_n_steps=10,
                *, tau_x=None, tau_y=None):
        """
        Predict a balanced, KL-unbalanced, or semi-relaxed entropic OT plan.

        Each side uses ``tau`` unless overridden by ``tau_x`` or ``tau_y``.
        A value of 1 fixes that marginal;
        0 < tau < 1 gives a KL penalty rho = epsilon * tau / (1 - tau).
        Thus (tau_x, tau_y)=(1, .5)
        fixes the X marginal and relaxes Y. The axes follow X_full/Y_full
        (RNA/ATAC for MOp), independently of label-transfer direction.
        Prediction parameters do not change the model's training tau.
        """
        tau_x = tau if tau_x is None else tau_x
        tau_y = tau if tau_y is None else tau_y
        for name, value in (("tau_x", tau_x), ("tau_y", tau_y)):
            if not isinstance(value, Real) or not 0. < value <= 1.:
                raise ValueError(f"{name} must satisfy 0 < {name} <= 1, got {value!r}")

        prior_cost = None if self.prior_cost is None else self.prior_cost["test"]
        cost = iot_model.get_full_cost(X_full=self.X_unpaired, Y_full=self.Y_unpaired,
                                       prior_cost=prior_cost)
        # Initialize potentials
        n_x = self.X_unpaired.shape[0]
        n_y = self.Y_unpaired.shape[0]
        g = torch.zeros(n_y, device=self.device, dtype=self.Y_unpaired.dtype)
        # do sinkhorn loop
        conv_flag = False
        eps = iot_model.epsilon
        for k in range(max_iter_sink):
            f = c_transf_potential(cost=cost.T, potential=g,
                                   log_n=math.log(n_y), eps=eps,
                                   use_keops=iot_model.use_keops, tau=tau_x)
            g = c_transf_potential(cost=cost, potential=f,
                                   log_n=math.log(n_x), eps=eps,
                                   use_keops=iot_model.use_keops, tau=tau_y)
            if (k + 1) % log_n_steps == 0 or k + 1 == max_iter_sink:
                # The latest g update satisfies Y's stationarity condition.
                # Check X against its own hard marginal or KL-damped target.
                marginal_x = iot_model.get_marginal(f=f, g=g, cost=cost)
                rho = None if tau_x == 1. else iot_model.rho(tau=tau_x)
                _, err_x = self.log_plan_marginal_mass(marginal_x=marginal_x,
                                                       balanced=tau_x == 1.,
                                                       f=f, rho=rho)
                conv_flag = err_x < self.sink_tol
                if conv_flag:
                    print(f"Prediction sinkhorn loop converged "
                          f"after {k + 1} iterations")
                    self.summary_update(name="n_iterations", value=k + 1)
                    break
        if not conv_flag:
            print("Prediction sinkhorn loop reached max_iter_sink")
        self.test_f = f.detach()
        self.test_g = g.detach()
