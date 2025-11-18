# mcts_agent.py
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

from ai.agent.common_agents import HexBoardProtocol
from hex.hex_board import Player

Coordinate = Tuple[int, int]


class MCTSNode:
    def __init__(
            self,
            parent: Optional["MCTSNode"],
            move: Optional[Coordinate],
            player_just_moved: Player,
            legal_moves: List[Coordinate],
    ) -> None:
        self.parent: Optional["MCTSNode"] = parent
        self.move: Optional[Coordinate] = move
        self.player_just_moved: Player = player_just_moved

        self.children: List["MCTSNode"] = []
        self.wins: float = 0.0
        self.visits: int = 0

        self.untried_moves: List[Coordinate] = list(legal_moves)

    def uct_select_child(self, exploration_constant: float) -> "MCTSNode":
        assert self.children, "No children to select from"

        log_parent_visits = math.log(self.visits + 1e-8)

        def score(child: "MCTSNode") -> float:
            if child.visits == 0:
                return float("inf")
            exploit = child.wins / child.visits
            explore = exploration_constant * math.sqrt(
                log_parent_visits / child.visits
            )
            return exploit + explore

        return max(self.children, key=score)

    def add_child(
            self,
            move: Coordinate,
            player_just_moved: Player,
            legal_moves: List[Coordinate],
    ) -> "MCTSNode":
        child = MCTSNode(
            parent=self,
            move=move,
            player_just_moved=player_just_moved,
            legal_moves=legal_moves,
        )
        self.untried_moves.remove(move)
        self.children.append(child)
        return child

    def update(self, winner: Optional[Player]) -> None:
        self.visits += 1

        if winner is None:
            self.wins += 0.5
        else:
            if winner == self.player_just_moved:
                self.wins += 1.0
            else:
                self.wins += 0.0


@dataclass
class MCTSAgent:
    simulations_per_move: int = 1000
    exploration_constant: float = math.sqrt(2.0)
    rollout_random_seed: Optional[int] = None

    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.rollout_random_seed)

    def select_move(self, board: HexBoardProtocol) -> Optional[Coordinate]:
        if board.is_game_over:
            return None

        legal_moves = board.legal_moves()
        if not legal_moves:
            return None

        current_player = board.current_player
        root_player_just_moved = current_player.other()

        root = MCTSNode(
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

            # ROLLOUT
            self._rollout(sim_board)

            # BACKPROP
            winner = sim_board.winner
            while node is not None:
                node.update(winner)
                node = node.parent

        if not root.children:
            return self._rng.choice(legal_moves)

        best_child = max(root.children, key=lambda n: n.visits)
        return best_child.move

    def _rollout(self, board: HexBoardProtocol) -> None:
        """
        Простая симуляция до конца:
        на каждом шаге выбираем случайный ход и применяем его.
        """
        while not board.is_game_over:
            moves = board.legal_moves()
            if not moves:
                break
            move = self._rng.choice(moves)
            board.play(*move)
