import torch

from semipaired.iot_model.base_iot_model import BaseIOT


class LowrankIOT(BaseIOT):
    def __init__(self, d_x, d_y, n_p, epsilon, gamma, lamb, tau, rank, device,
                 semi_discrete, use_keops):
        super().__init__(d_x=d_x, d_y=d_y, n_p=n_p, epsilon=epsilon,
                         gamma=gamma, lamb=lamb, tau=tau, device=device,
                         use_keops=use_keops, semi_discrete=semi_discrete)
        self.rank = rank
        self.f_idx_start = self.d_x * self.rank + self.d_y * self.rank
        B_x = torch.randn(self.d_x, self.rank, device=self.device) / 10
        B_y = torch.randn(self.rank, self.d_y, device=self.device) / 10
        self.params["B_x"] = B_x.requires_grad_(True)
        self.params["B_y"] = B_y.requires_grad_(True)

    def get_init_tensorparams(self):
        if self.semi_discrete:
            return torch.cat([self.params["B_x"].view(-1), self.params["B_y"].view(-1),
                              self.params["f"]])
        else:
            return torch.cat([self.params["B_x"].view(-1), self.params["B_y"].view(-1),
                              self.params["f"], self.params["g"]])

    def get_A(self, tensor_p=None):
        B_x, B_y = self.get_factors(tensor_p)
        A = B_x @ B_y
        return A

    def get_factors(self, tensor_p=None):
        if tensor_p is None:
            B_x = self.params["B_x"]
            B_y = self.params["B_y"]
        else:
            kx = self.d_x * self.rank
            ky = self.d_y * self.rank
            B_x = tensor_p[:kx].view(self.d_x, self.rank)
            B_y = tensor_p[kx:kx + ky].view(self.rank, self.d_y)
        return B_x, B_y

    def get_trace(self, X_paired, Y_paired, tensor_p=None):
        B_x, B_y = self.get_factors(tensor_p)
        n_p = X_paired.shape[0]
        # is einsum optimizing the order of multiplications or can we do it better?
        trace = (
                torch.einsum('ij,jr,rk,ik->i', X_paired, B_x, B_y, Y_paired)
                / n_p
        ).sum()
        return trace

    def get_learnt_cost(self, X_full, Y_full, tensor_p=None):
        B_x, B_y = self.get_factors(tensor_p)
        # use https://pytorch.org/docs/2.1/generated/torch.linalg.multi_dot.html ?
        cost = (X_full @ B_x) @ (B_y @ Y_full.T)
        return cost


    def regularization_loss(self, tensor_p=None):
        B_x, B_y = self.get_factors(tensor_p)
        return (B_x.norm() ** 2 + B_y.norm() ** 2) * self.gamma / 2

    def manually_update_params(self, tensor_p):
        kx = self.d_x * self.rank
        ky = self.d_y * self.rank
        self.params["B_x"] = tensor_p[:kx].view(self.d_x, self.rank)
        self.params["B_y"] = tensor_p[kx:kx + ky].view(self.rank, self.d_y)
        self.params["f"] = tensor_p[kx + ky:kx + ky + self.n_p]
        if not self.semi_discrete:
            self.params["g"] = tensor_p[kx + ky + self.n_p:]
        return self.params
