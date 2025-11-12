import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class PolicyValueNet(nn.Module):
    """
    Политика+ценность для AlphaZero по Hex.

    Вход:  x  — тензор формы (B, 3, N, N)
           3 плоскости: [камни чёрных, камни белых, плоскость 'кто ходит']

    Выход: policy_logits — (B, N*N) незанормированные логиты вероятностей ходов
           value        — (B, 1) скаляр оценки позиции в [-1, 1]
    """

    def __init__(self, board_size: int, in_channels: int = 3, channels: int = 128, blocks: int = 6):
        super().__init__()
        self.N = board_size
        self.board_size = board_size
        self.N2 = board_size * board_size

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Trunk
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * self.board_size * self.board_size, self.N2)

        # Value head
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(self.board_size * self.board_size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, legal_mask: torch.Tensor | None = None):
        """
        x: (B, 3, N, N)
        legal_mask: (B, N*N) с 1 для легальных действий и 0 для запрещённых (опционально).
                    Если задан, запрещённым действиям режем логиты большим отриц. числом.
        """
        B = x.shape[0]
        h = self.trem(self.stem(x)) if False else self.trunk(self.stem(x))  # keep readable path

        # policy
        p = self.policy_head(h)  # (B, 2, N, N)
        p = p.reshape(B, -1)  # (B, 2*N*N)
        policy_logits = self.policy_fc(p)  # (B, N*N)

        if legal_mask is not None:
            # маскируем незаконные ходы
            policy_logits = policy_logits.masked_fill(legal_mask == 0, float("-1e9"))

        # value
        v = self.value_head(h)  # (B, 1, N, N)
        v = v.reshape(B, -1)  # (B, N*N)
        value = self.value_fc(v)  # (B, 1) в [-1,1]

        return policy_logits, value

    @torch.no_grad()
    def predict(self, x: torch.Tensor, legal_mask: torch.Tensor | None = None):
        """
        Удобный инференс: возвращает (policy_probs, value),
        где policy_probs = softmax(policy_logits по легальным действиям).
        """
        logits, value = self.forward(x, legal_mask=legal_mask)
        policy = F.softmax(logits, dim=1)
        return policy, value
