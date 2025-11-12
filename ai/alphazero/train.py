import torch
import torch.nn as nn
import torch.optim as optim

from .network import PolicyValueNet


class AlphaZeroTrainer:
    def __init__(self, size: int, lr: float = 1e-3, wd: float = 1e-4):
        self.model = PolicyValueNet(size)
        self.opt = optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        self.kl = nn.KLDivLoss(reduction="batchmean")
        self.mse = nn.MSELoss()

    def step(self, s, pi_target, v_target):
        s = torch.tensor(s, dtype=torch.float32)
        pi_target = torch.tensor(pi_target, dtype=torch.float32)
        v_target = torch.tensor(v_target, dtype=torch.float32)
        p, v = self.model(s)
        p_log = torch.log_softmax(p, dim=1)
        pi = torch.softmax(pi_target, dim=1)
        loss_p = self.kl(p_log, pi)
        loss_v = self.mse(v.squeeze(1), v_target)
        loss = loss_p + loss_v
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return float(loss.item())
