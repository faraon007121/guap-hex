from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HexPolicyNet(nn.Module):
    """
    DCNN для предсказания хода в Hex по Gao et al. (2017).

    Основная идея (адаптировано под произвольный размер доски H×W):
      - Вход: тензор формы [B, C, H_pad, W_pad],
        где H_pad = H + 4, W_pad = W + 4 (доска + 2 ряда паддинга с каждой стороны).
      - 1-й слой: 5×5 conv, w фильтров, stride=1, без padding → [B, w, H, W]
      - 2..d-1 слои: 3×3 conv, w фильтров, padding=1 → сохраняют размер [B, w, H, W]
      - последний слой: 1×1 conv, 1 фильтр → [B, 1, H, W]
      - добавляется позиционное смещение (bias per cell) → softmax по H*W

    Параметры конструктора:
      in_channels  — число входных плоскостей (у Gao это 9).
      board_size   — (H, W) реальной доски БЕЗ паддинга.
      depth_d      — число conv-слоёв d (>1), у Gao лучше всего работало d=8.
      width_w      — число фильтров w в скрытых conv-слоях (например, 128).
    """

    def __init__(
        self,
        in_channels: int,
        board_size: Tuple[int, int],
        depth_d: int = 8,
        width_w: int = 128,
    ) -> None:
        super().__init__()

        if depth_d < 2:
            raise ValueError("depth_d must be >= 2")

        self.in_channels = in_channels
        self.board_height, self.board_width = board_size
        self.depth_d = depth_d
        self.width_w = width_w

        # Первый слой: 5x5, без padding — "съедаем" по 2 клетки с каждой стороны.
        # Предполагаем, что на входе уже есть паддинг 2 клетки вокруг доски.
        self.conv_first = nn.Conv2d(
            in_channels,
            width_w,
            kernel_size=5,
            stride=1,
            padding=0,
            bias=True,
        )

        # Промежуточные слои: (d-2) штук 3×3 с padding=1, чтобы сохранять размер H×W
        middle_layers = []
        for _ in range(depth_d - 2):
            middle_layers.append(
                nn.Conv2d(
                    width_w,
                    width_w,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=True,
                )
            )
        self.conv_middle = nn.ModuleList(middle_layers)

        # Финальный 1×1 conv → один логит на каждую клетку доски
        self.conv_head = nn.Conv2d(
            width_w,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,  # bias вынесем в отдельный position_bias
        )

        # Позиционный bias: отдельный параметр на каждую клетку [1, 1, H, W]
        self.position_bias = nn.Parameter(
            torch.zeros(1, 1, self.board_height, self.board_width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H_pad, W_pad],
           где H_pad = H + 4, W_pad = W + 4.

        Возвращает:
          logits: [B, H*W] — НЕ нормализованные логиты по всем клеткам
          probs:  [B, H*W] — распределение вероятностей (softmax).
        """
        # Первый conv: [B, C, H+4, W+4] → [B, w, H, W]
        x = self.conv_first(x)
        x = F.relu(x)

        # Промежуточные conv: всегда [B, w, H, W]
        for conv in self.conv_middle:
            x = conv(x)
            x = F.relu(x)

        # Финальный 1×1 conv: [B, w, H, W] → [B, 1, H, W]
        x = self.conv_head(x)

        # Добавляем позиционный bias: [1,1,H,W] бродкастится по батчу
        x = x + self.position_bias

        # Приводим к [B, H*W]
        batch_size = x.shape[0]
        logits = x.view(batch_size, -1)

        # Softmax по всем клеткам доски
        probs = F.softmax(logits, dim=1)

        return logits, probs
