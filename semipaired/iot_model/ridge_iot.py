import torch

from semipaired.iot_model.base_iot_model import BaseIOT


class RidgeIOT(BaseIOT):
    def __init__(self, d_x, d_y, n_p, epsilon, gamma, lamb, tau, device,
                 semi_discrete, use_keops):
        super().__init__(d_x=d_x, d_y=d_y, n_p=n_p, epsilon=epsilon,
                         gamma=gamma, lamb=lamb, device=device, tau=tau,
                         use_keops=use_keops, semi_discrete=semi_discrete)
        self.f_idx_start = self.d_x * self.d_y
        A = torch.randn(self.d_x, self.d_y, device=self.device) / 10
        self.params["A"] = A.requires_grad_(True)

    def get_init_tensorparams(self):
        if self.semi_discrete:
            return torch.cat([self.params["A"].view(-1), self.params["f"]])
        else:
            return torch.cat([self.params["A"].view(-1),
                              self.params["f"], self.params["g"]])

    def get_A(self, tensor_p=None):
        if tensor_p is None:
            A = self.params["A"]
        else:
            A = tensor_p[:self.d_x * self.d_y].view(self.d_x, self.d_y)
        return A

    def regularization_loss(self, tensor_p=None):
        A = self.get_A(tensor_p)
        return (A.norm() ** 2) * self.gamma / 2

    def manually_update_params(self, tensor_p):
        k = self.d_x * self.d_y
        self.params["A"] = tensor_p[:k].view(self.d_x, self.d_y)
        self.params["f"] = tensor_p[k:k + self.n_p]
        if not self.semi_discrete:
            self.params["g"] = tensor_p[k + self.n_p:]
        return self.params
