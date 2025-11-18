# mcts_gnn_agent.py
from __future__ import annotations

import math
import random
import copy
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import torch

from ai.agent.common_agents import HexBoardProtocol, Agent
from hex.hex_board import Player
from ai.gnn.gnn_value import HexGNNValueNet
from hex.gnn_encoding import encode_board_as_graph

Coordinate = Tuple[int, int]


class GnnMCTSNode:
    """
    Узел дерева для GNN+MCTS.

    Главное отличие от обычного MCTSNode:
      - update принимает не winner, а value (ожидаемую оценку для root_player).
    """

    def __init__(
        self,
        parent: Optional["GnnMCTSNode"],
        move: Optional[Coordinate],
        player_just_moved: Player,
        legal_moves: List[Coordinate],
    ) -> None:
        self.parent: Optional["GnnMCTSNode"] = parent
        self.move: Optional[Coordinate] = move
        self.player_just_moved: Player = player_just_moved

        self.children: List["GnnMCTSNode"] = []
        self.value_sum: float = 0.0
        self.visits: int = 0

        self.untried_moves: List[Coordinate] = list(legal_moves)

    def uct_select_child(self, exploration_constant: float) -> "GnnMCTSNode":
        assert self.children, "Нет детей для выбора"

        log_parent_visits = math.log(self.visits + 1e-8)

        def score(child: "GnnMCTSNode") -> float:
            if child.visits == 0:
                return float("inf")
            mean_value = child.value_sum / child.visits
            explore = exploration_constant * math.sqrt(
                log_parent_visits / child.visits
            )
            return mean_value + explore

        return max(self.children, key=score)

    def add_child(
        self,
        move: Coordinate,
        player_just_moved: Player,
        legal_moves: List[Coordinate],
    ) -> "GnnMCTSNode":
        child = GnnMCTSNode(
            parent=self,
            move=move,
            player_just_moved=player_just_moved,
            legal_moves=legal_moves,
        )
        self.untried_moves.remove(move)
        self.children.append(child)
        return child

    def update(self, value_for_root_player: float) -> None:
        """
        Обновляем накопленное значение:
          - value_for_root_player ∈ [-1,1]: чем больше, тем лучше для root_player.
        """
        self.visits += 1
        self.value_sum += value_for_root_player


@dataclass
class GnnMCTSAgent:
    """
    MCTS-агент, использующий GNN для оценки листьев (value network).

    На каждый ход:
      - строится MCTS-дерево,
      - в листьях вместо random rollout вызывается GNN,
      - далее значение backprop-ится вверх.
    """
    gnn: HexGNNValueNet
    simulations_per_move: int = 800
    exploration_constant: float = math.sqrt(2.0)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    rollout_random_seed: Optional[int] = None

    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.rollout_random_seed)
        self.gnn.to(self.device)
        self.gnn.eval()  # на всякий случай, если используем BatchNorm / Dropout и т.п.

    def select_move(self, board: HexBoardProtocol) -> Optional[Coordinate]:
        if board.is_game_over:
            return None

        legal_moves = board.legal_moves()
        if not legal_moves:
            return None

        root_player = board.current_player
        root_player_just_moved = root_player.other()

        root = GnnMCTSNode(
            parent=None,
            move=None,
            player_just_moved=root_player_just_moved,
            legal_moves=legal_moves,
        )

        for _ in range(self.simulations_per_move):
            sim_board = copy.deepcopy(board)
            node = root

            # SELECTION
            while (
                not sim_board.is_game_over
                and not node.untried_moves
                and node.children
            ):
                node = node.uct_select_child(self.exploration_constant)
                if node.move is not None:
                    r, c = node.move
                    sim_board.play(r, c)

            # EXPANSION
            if not sim_board.is_game_over and node.untried_moves:
                move = self._rng.choice(node.untried_moves)
                player_to_move = sim_board.current_player
                sim_board.play(*move)
                child = node.add_child(
                    move=move,
                    player_just_moved=player_to_move,
                    legal_moves=sim_board.legal_moves(),
                )
                node = child

            # EVALUATION через GNN (вместо rollout)
            value = self._evaluate_with_gnn(sim_board, root_player)
            # BACKPROP
            while node is not None:
                node.update(value_for_root_player=value)
                node = node.parent

        if not root.children:
            return self._rng.choice(legal_moves)

        # выбираем ребёнка с наибольшим числом посещений
        best_child = max(root.children, key=lambda n: n.visits)
        return best_child.move

    # ==========================
    # Оценка позиции через GNN
    # ==========================

    def _evaluate_with_gnn(
        self,
        board: HexBoardProtocol,
        root_player: Player,
    ) -> float:
        """
        Оцениваем позицию через GNN.

        В обучении value-сеть смотрит на доску глазами игрока, который делает ход.
        Поэтому здесь:
          1) perspective = текущий игрок leaf_player = board.current_player
          2) GNN выдаёт value_leaf ∈ [-1,1] "насколько хорошо leaf_player"
          3) переводим в систему root_player (если leaf != root → меняем знак).
        """
        # Игрок, который ходит в этой позиции (как в обучении)
        leaf_player = board.current_player

        # Кодируем граф с этой перспективы
        x, adj, player_vec = encode_board_as_graph(
            board=board,
            perspective=leaf_player,
        )
        x = x.to(self.device)
        adj = adj.to(self.device)
        player_vec = player_vec.to(self.device)

        with torch.no_grad():
            value_leaf = float(self.gnn(x, adj, player_vec).item())  # для leaf_player

        # Переводим value в координаты root_player
        if leaf_player is root_player:
            value_root = value_leaf
        else:
            value_root = -value_leaf

        return value_root
