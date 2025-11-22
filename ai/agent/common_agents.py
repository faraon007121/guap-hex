from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol, Tuple, Optional, List

from hex.hex_board import OffsetHexBoard, Player

Coordinate = Tuple[int, int]


# ==========================
# Протокол для доски Hex
# ==========================

class HexBoardProtocol(Protocol):
    """
    Минимальный интерфейс доски, с которым умеют работать агенты.

    Это позволяет:
      - не завязываться на конкретную реализацию (OffsetHexBoard, AxialHexBoard и т.д.),
      - легко подменять доску/топологию в экспериментах.
    """

    @property
    def current_player(self) -> Player: ...

    @property
    def is_game_over(self) -> bool: ...

    @property
    def winner(self) -> Optional[Player]: ...

    def legal_moves(self) -> List[Coordinate]: ...

    def play(self, row: int, col: int) -> None: ...


# ==========================
# Базовый интерфейс агента
# ==========================

class Agent(Protocol):
    """
    Базовый протокол агента.

    Любой агент должен уметь:
      - получить текущее состояние доски,
      - вернуть ход (row, col) или None, если ходов нет.
    """

    def select_move(self, board: HexBoardProtocol) -> Optional[Coordinate]:
        ...


# ==========================
# RandomAgent — базовый baseline
# ==========================

@dataclass
class RandomAgent:
    """
    Самый простой baseline-агент:
      - выбирает равновероятно один ход из legal_moves().
      - Не смотрит ни на стратегию, ни на историю, ни на координатную модель.

    Это будет:
      - нижняя планка качества для всех последующих агентов,
      - референс для оценки GNN+MCTS и других моделей.
    """

    def select_move(self, board: HexBoardProtocol) -> Optional[Coordinate]:
        moves = board.legal_moves()
        if not moves:
            return None
        return random.choice(moves)


# ==========================
# Утилита: сыграть одну партию
# ==========================

def play_game(
        board: HexBoardProtocol,
        black_agent: Agent,
        white_agent: Agent,
        verbose: bool = False,
) -> Optional[Player]:
    """
    Запускает одну игру между двумя агентами на переданной доске.

    Считаем, что:
      - Player.BLACK ходит первым,
      - board.current_player уже установлен соответствующе.

    Возвращает:
      - winner (Player.BLACK / Player.WHITE) или None, если вдруг ничья (в Hex её быть не должно).
    """
    if verbose:
        print("Начинаем игру. Текущий игрок:", board.current_player)

    while not board.is_game_over:
        current = board.current_player
        agent = black_agent if current is Player.BLACK else white_agent
        move = agent.select_move(board)

        if move is None:
            # Нет ходов — доска полна или ошибка
            if verbose:
                print(f"{current} не может сделать ход.")
            break

        r, c = move
        if verbose:
            print(f"{current} ходит в ({r}, {c})")
        board.play(r, c)

        if verbose:
            print(board)
            print("-" * 40)

    if verbose:
        print("Игра окончена. Победитель:", board.winner)

    return board.winner


# ==========================
# Утилита: мини-турнир
# ==========================

def evaluate_agents(
        games: int,
        board_size: Tuple[int, int],
        black_agent: Agent,
        white_agent: Agent,
        board_cls=OffsetHexBoard,
        swap_colors: bool = True,
) -> Tuple[float, float]:
    """
    Прогоняет серию игр между двумя агентами и возвращает win-rate.
    Теперь включает:
      - логирование прогресса,
      - замеры времени каждой игры,
      - общее время эксперимента.
    """

    print(f"\n=== EVALUATION STARTED ===")
    print(f"Games: {games}")
    print(f"Board size: {board_size[0]}x{board_size[1]}")
    print(f"Swap colors: {swap_colors}")
    print(f"White agent: {type(white_agent).__name__}")
    print(f"Black agent: {type(black_agent).__name__}")
    print("=====================================\n")

    start_total = time.time()

    black_wins = 0
    white_wins = 0

    height, width = board_size

    for i in range(games):
        print(f"[Game {i + 1}/{games}] ----------------------------")

        # создаём новую доску
        board = board_cls(height=height, width=width, first_player=Player.WHITE)

        # свап агентов
        if swap_colors and (i % 2 == 1):
            b_agent = white_agent
            w_agent = black_agent
            print("  (swap) BLACK ← white_agent, WHITE ← black_agent")
        else:
            b_agent = black_agent
            w_agent = white_agent

        game_start = time.time()

        winner = play_game(board, b_agent, w_agent, verbose=False)
        game_end = time.time()

        print(f"  Winner: {winner}")
        print(f"  Duration: {game_end - game_start:.2f} sec")

        if winner is Player.BLACK:
            if swap_colors and (i % 2 == 1):
                white_wins += 1  # white_agent играл чёрными
            else:
                black_wins += 1
        elif winner is Player.WHITE:
            if swap_colors and (i % 2 == 1):
                black_wins += 1
            else:
                white_wins += 1

        print(f"  Score so far: BLACK {black_wins} — WHITE {white_wins}\n")

    total = max(1, black_wins + white_wins)
    wr_black = black_wins / total
    wr_white = white_wins / total

    total_time = time.time() - start_total

    print("=====================================")
    print("=== EVALUATION FINISHED ===")
    print(f"Total time: {total_time:.2f} sec")
    print(f"Final win-rates:")
    print(f"  WHITE: {wr_white:.3f}")
    print(f"  BLACK: {wr_black:.3f}")
    print("=====================================\n")

    return wr_white, wr_black
