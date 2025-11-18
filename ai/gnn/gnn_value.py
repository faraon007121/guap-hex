# gnn_value.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConv(nn.Module):
    """
    Очень простой граф-свёрточный слой:
      H' = ReLU(A_hat @ H @ W),
    где A_hat — матрица смежности с self-loop'ами (и опциональной нормировкой).
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x:   [B, N, F]
        adj: [B, N, N] — бинарная/вещественная матрица смежности
        """
        # агрегируем соседей
        h = torch.bmm(adj, x)  # [B, N, N] x [B, N, F] -> [B, N, F]
        h = self.lin(h)
        return F.relu(h)


class HexGNNValueNet(nn.Module):
    """
    GNN для оценки позиции Hex (value network).

    Вход:
      x:        [B, N, F] — признаки вершин (клеток)
      adj:      [B, N, N] — матрица смежности
      player:   [B, 1] или [B, 2] — код игрока (например, one-hot BLACK/WHITE)

    Выход:
      value:    [B] в диапазоне [-1, 1]
                (положительное — хорошо для "perspective" игрока, отрицательное — плохо)
    """

    def __init__(
        self,
        num_node_features: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        player_dim: int = 2,
    ) -> None:
        super().__init__()

        self.num_layers = num_layers

        layers = []
        in_dim = num_node_features
        for i in range(num_layers):
            out_dim = hidden_dim
            layers.append(GraphConv(in_dim, out_dim))
            in_dim = out_dim
        self.gnn_layers = nn.ModuleList(layers)

        # после глобального pooling добавим информацию о игроке
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + player_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),  # ограничиваем value в [-1, 1]
        )

    def forward(
        self,
        x: torch.Tensor,        # [B, N, F]
        adj: torch.Tensor,      # [B, N, N]
        player: torch.Tensor,   # [B, 2] one-hot: [1,0]=BLACK, [0,1]=WHITE, к примеру
    ) -> torch.Tensor:
        h = x
        for layer in self.gnn_layers:
            h = layer(h, adj)  # [B, N, H]

        # global mean pooling по вершинам
        h_graph = h.mean(dim=1)  # [B, H]

        # конкатенируем с информацией о текущем игроке / перспективе
        h_cat = torch.cat([h_graph, player], dim=-1)  # [B, H + player_dim]

        value = self.value_head(h_cat).squeeze(-1)  # [B]
        return value
