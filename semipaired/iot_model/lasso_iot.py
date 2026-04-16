import torch

from semipaired.iot_model.base_iot_model import BaseIOT


class LassoIOT(BaseIOT):
    def __init__(self, d_x, d_y, n_p, epsilon, gamma, lamb, tau, device,
                 semi_discrete, use_keops):
        super().__init__(d_x=d_x, d_y=d_y, n_p=n_p, epsilon=epsilon,
                         gamma=gamma, lamb=lamb, device=device, tau=tau,
                         use_keops=use_keops, semi_discrete=semi_discrete)
        self.f_idx_start = 2 * self.d_x * self.d_y
        u = torch.randn(self.d_x, self.d_y, device=self.device) / 10
        v = torch.randn(self.d_x, self.d_y, device=self.device) / 10
        self.params["u"] = u.requires_grad_(True)
        self.params["v"] = v.requires_grad_(True)

    def get_uv(self, tensor_p=None):
        if tensor_p is None:
            u = self.params["u"]
            v = self.params["v"]
        else:
            k = self.d_x * self.d_y
            u = tensor_p[:k].view(self.d_x, self.d_y)
            v = tensor_p[k:2*k].view(self.d_x, self.d_y)
        return u, v

    def get_init_tensorparams(self):
        if self.semi_discrete:
            return torch.cat([self.params["u"].view(-1), self.params["v"].view(-1),
                              self.params["f"]])
        else:
            return torch.cat([self.params["u"].view(-1), self.params["v"].view(-1),
                              self.params["f"], self.params["g"]])

    def get_A(self, tensor_p=None):
        u, v = self.get_uv(tensor_p)
        A = u * v
        return A


    def regularization_loss(self, tensor_p=None):
        u, v = self.get_uv(tensor_p)
        return (u.norm() ** 2 + v.norm() ** 2) * self.gamma / 2

    def manually_update_params(self, tensor_p):
        k = self.d_x * self.d_y
        self.params["u"] = tensor_p[:k].view(self.d_x, self.d_y)
        self.params["v"] = tensor_p[k:2*k].view(self.d_x, self.d_y)
        self.params["f"] = tensor_p[2*k:2*k + self.n_p]
        if not self.semi_discrete:
            self.params["g"] = tensor_p[2*k + self.n_p:]
        return self.params
