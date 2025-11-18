from __future__ import annotations

from typing import Tuple

import torch

from ai.agent.common_agents import HexBoardProtocol
from hex.hex_board import Player, CellState


def encode_board_as_graph(
        board: HexBoardProtocol,
        perspective: Player,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Преобразует состояние доски в граф для GNN.

    Возвращает:
      x:      [1, N, F] — признаки вершин (батч из 1 позиции)
      adj:    [1, N, N] — матрица смежности
      player: [1, 2]    — one-hot код "perspective" игрока
    """
    H = board.height
    W = board.width
    N = H * W
    F = 3  # [is_ours, is_theirs, is_empty]

    # Вершинные фичи
    x = torch.zeros((1, N, F), dtype=torch.float32)

    def idx(r: int, c: int) -> int:
        return r * W + c

    for r in range(H):
        for c in range(W):
            node_id = idx(r, c)
            cell = board.cell_state(r, c)
            if cell is CellState.EMPTY:
                x[0, node_id, 2] = 1.0
            else:
                is_persp = (cell is CellState.from_player(perspective))
                if is_persp:
                    x[0, node_id, 0] = 1.0
                else:
                    x[0, node_id, 1] = 1.0

    # Матрица смежности
    adj = torch.zeros((1, N, N), dtype=torch.float32)
    for r in range(H):
        for c in range(W):
            i = idx(r, c)
            # self-loop
            adj[0, i, i] = 1.0
            for nr, nc in board.neighbors(r, c):
                j = idx(nr, nc)
                adj[0, i, j] = 1.0
                adj[0, j, i] = 1.0  # двунаправленно

    # Код игрока (one-hot)
    if perspective is Player.BLACK:
        player_vec = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    else:
        player_vec = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    return x, adj, player_vec
