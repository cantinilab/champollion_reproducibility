from abc import abstractmethod
import math
import torch
from pykeops.torch import LazyTensor


class BaseIOT:
    def __init__(self, d_x, d_y, n_p, epsilon, gamma, device,
                 lamb, use_keops, semi_discrete, tau):
        self.semi_discrete = semi_discrete
        self.use_keops = use_keops

        self.n_p = n_p
        self.d_x = d_x
        self.d_y = d_y
        self.f_idx_start = None

        self.device = device

        self.epsilon = epsilon
        self.gamma = gamma
        self.lamb = lamb
        self.tau = tau
        if  tau <= 0.  or tau > 1.:
            raise ValueError("The tau argument should be between 0. and 1.")
        self.balanced = self.tau == 1.

        f = torch.randn(self.n_p, device=self.device) / 10
        self.params = {"f": f.requires_grad_(semi_discrete)}
        if not semi_discrete:
            self.params["g"] = torch.randn(self.n_p, device=self.device) / 10

    @abstractmethod
    def regularization_loss(self, tensor_p=None):
        pass

    def get_trace(self, X_paired, Y_paired, tensor_p=None):
        A = self.get_A(tensor_p)
        if self.use_keops:
            # Transform Y: (n_p, d_2) -> (n_p, d_1)
            AY = Y_paired @ A.T  # Compute A * Y (d_2 -> d_1), resulting in (n_p, d_1)

            # Convert to LazyTensors
            X_i = LazyTensor(X_paired[:, None, :])  # (n_p, 1, d_1) - Broadcasting
            AY_i = LazyTensor(AY[:, None, :])  # (n_p, 1, d_1) - Broadcasting

            # Compute x_i^T * (A * y_i) and sum over all i
            trace = (X_i * AY_i).sum(dim=2).sum(dim=0) / self.n_p
        else:
            trace = (
                    torch.einsum('ij,jk,ik->i', X_paired, A, Y_paired)
                    / self.n_p
            ).sum()
        return trace

    def get_learnt_cost(self, X_full, Y_full, tensor_p=None):
        A = self.get_A(tensor_p)
        if self.use_keops:
            # Transform Y: (n2, d2) -> (n2, d1)
            AY = Y_full @ A.T  # Apply A to Y (d2 -> d1), resulting in (n2, d1)

            # Convert to KeOps LazyTensors
            X_i = LazyTensor(X_full[:, None, :])  # (n1, 1, d1) - Broadcast along axis 1
            AY_j = LazyTensor(AY[None, :, :])  # (1, n2, d1) - Broadcast along axis 0

            # Compute X_i^T * (A * Y_j)
            cost = (X_i * AY_j).sum(dim=2)
        else:
            cost = X_full @ A @ Y_full.T
        return cost

    def get_optim_params(self):
        if self.semi_discrete:
            return list(self.params.values())
        else:
            return [v for k, v in self.params.items() if k not in ["f", "g"]]

    def get_full_cost(self, X_full, Y_full, prior_cost, tensor_p=None):
        learnt_cost = self.get_learnt_cost(X_full=X_full, Y_full=Y_full,
                                           tensor_p=tensor_p)
        if prior_cost is not None:
            return learnt_cost + self.lamb * prior_cost
        else:
            return learnt_cost

    def get_plan(self, cost, f=None, g=None, n_x=None, n_y=None, tensor_p=None):
        if f is None or g is None:
            f, g = self.get_potentials(cost=cost, tensor_p=tensor_p)
        if n_x is None or n_y is None:
            n_x = self.n_p
            n_y = self.n_p
        if self.use_keops:
            pot_f = LazyTensor(f.view(-1, 1, 1))
            pot_g = LazyTensor(g.view(1, -1, 1))
        else:
            pot_f = f[:, None]
            pot_g = g[None, :]
        plan = (((pot_f + pot_g - cost) / self.epsilon).exp()
                / (n_x * n_y))
        return plan

    def rho(self, tau=None):
        if tau is None:
            tau = self.tau
        if tau == 1.:
            raise ValueError("when tau = 1, we're using balanced OT and the "
                             "corresponding rho which is +infinity should "
                             "never be called")
        else:
            return tau * self.epsilon / (1 - tau)

    def get_potentials(self, cost, tensor_p=None):
        if tensor_p is None:
            f = self.params["f"]
        else:
            f = tensor_p[self.f_idx_start:self.f_idx_start + self.n_p]

        if self.semi_discrete:
            log_n_x = math.log(self.n_p)
            g = c_transf_potential(cost=cost, potential=f, log_n=log_n_x,
                                   eps=self.epsilon, use_keops=self.use_keops,
                                   tau=self.tau)
        else:
            if tensor_p is None:
                g = self.params["g"]
            else:
                g = tensor_p[self.f_idx_start + self.n_p:]
        return f, g

    def sinkhorn_update(self, g, cost):
        f_new = c_transf_potential(cost=cost.T, potential=g,
                                   log_n=math.log(cost.shape[1]), eps=self.epsilon,
                                   use_keops=self.use_keops, tau=self.tau)
        g_new = c_transf_potential(cost=cost, potential=f_new,
                                   log_n=math.log(cost.shape[0]), eps=self.epsilon,
                                   use_keops=self.use_keops, tau=self.tau)

        return f_new, g_new

    def get_marginal(self, f, g, cost):
        n_x = f.shape[0]
        n_y = g.shape[0]
        # here we don't want the same as the sinkhorn update hence tau=1
        # indeed the c_transf naturally occurs when summing the plan over one axis
        # so we use the same function as this factorizes the code but set tau = 1
        f_tilde = c_transf_potential(cost=cost.T, potential=g,
                                     log_n=math.log(n_y),
                                     eps=self.epsilon, use_keops=self.use_keops, tau=1.)
        return ((f - f_tilde) /self.epsilon).exp() / n_x

    def plan_sum_term(self, f, g, cost):
        plan = self.get_plan(f=f, g=g, cost=cost)
        return plan.sum(dim=1).sum()

    def iot_loss(self, X_full, Y_full, X_paired, Y_paired, prior_cost, tensor_p=None,
                 return_marginal=False, n_iter_sink=1):
        trace = self.get_trace(X_paired=X_paired, Y_paired=Y_paired, tensor_p=tensor_p)
        cost = self.get_full_cost(X_full, Y_full, prior_cost=prior_cost,
                                  tensor_p=tensor_p)
        f, g = self.get_potentials(cost=cost, tensor_p=tensor_p)

        n_x = X_full.shape[0]
        n_y = Y_full.shape[0]

        outputs = {"marginal_x": None}
        outputs["trace_term"] = trace.detach().item()
        obj = trace
        if self.semi_discrete:
            if self.balanced:
                phi_f = f
                phi_g = g
            else:
                rho = self.rho()
                phi_f = - rho * (- f / rho).exp()
                phi_g = - rho * (- g / rho).exp()
            obj += - ((phi_f / n_x).sum() + (phi_g / n_y).sum())
        else:
            with torch.no_grad():
                for _ in range(n_iter_sink):
                    f, g = self.sinkhorn_update(g=g, cost=cost)
            self.params["f"] = f
            self.params["g"] = g
            obj += self.epsilon * self.plan_sum_term(f=f, g=g, cost=cost)
        if return_marginal:
            with torch.no_grad():
                outputs["marginal_x"] = self.get_marginal(f=f, g=g, cost=cost)
        outputs["obj_loss"] = obj
        return outputs

    def eval(self):
        """
        Stop computing gradients for the parameters of the model.
        :return:
        """
        for param in self.get_optim_params():
            param.requires_grad_(False)


def c_transf_potential(cost, potential, log_n, eps, use_keops, tau):
    if use_keops:
        expanded_potential = LazyTensor(potential.view(potential.shape[0], 1), axis=0)
    else:
        expanded_potential = potential[:, None]
    out_potential = -tau * eps * (((-cost + expanded_potential) / eps) - log_n).logsumexp(dim=0)
    return out_potential.view(-1)
