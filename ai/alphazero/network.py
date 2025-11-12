import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.relu(x + h)


class PolicyValueNet(nn.Module):
    def __init__(self, size: int, ch: int = 128, blocks: int = 6):
        super().__init__()
        self.size = size
        self.stem = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.head_p = nn.Sequential(
            nn.Conv2d(ch, 2, 1), nn.BatchNorm2d(2), nn.ReLU(inplace=True),
            nn.Flatten(), nn.Linear(2 * size * size, size * size)
        )
        self.head_v = nn.Sequential(
            nn.Conv2d(ch, 1, 1), nn.BatchNorm2d(1), nn.ReLU(inplace=True),
            nn.Flatten(), nn.Linear(size * size, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 1), nn.Tanh()
        )

    def forward(self, x):
        h = self.trunk(self.stem(x))
        p = self.head_p(h)
        v = self.head_v(h)
        return p, v
