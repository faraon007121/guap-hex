from __future__ import annotations

from enum import Enum
from typing import List, Tuple, Optional, Callable, Iterable

Coordinate = Tuple[int, int]  # (row, col)


class Player(Enum):
    """
    Игроки в Hex.

    WHITE  — соединяет ЛЕВУЮ и ПРАВУЮ стороны (West–East).
    BLACK   — соединяет ВЕРХНЮЮ и НИЖНЮЮ стороны (North–South).
    """
    WHITE = 1
    BLACK = 2

    def other(self) -> "Player":
        return Player.BLACK if self is Player.WHITE else Player.WHITE


class CellState(Enum):
    EMPTY = 0
    WHITE = 1
    BLACK = 2

    @staticmethod
    def from_player(player: Player) -> "CellState":
        return CellState.WHITE if player is Player.WHITE else CellState.BLACK


# ============================================================
# ВНУТРЕННЕЕ "ЯДРО" С ОБЩЕЙ ЛОГИКОЙ ИГРЫ (БЕЗ ЗНАНИЙ О КООРДИНАТАХ)
# ============================================================

class _HexBoardCore:
    """
    Общее ядро для реализации Hex.

    Здесь:
      - хранится доска;
      - реализованы play(), legal_moves(), проверка победы;
      - отслеживаются текущий игрок, конец игры и победитель.

    Отличия координатных систем передаются через функцию neighbors_fn.
    """

    def __init__(self, height: int, width: int, first_player: Player = Player.WHITE) -> None:
        if height <= 0 or width <= 0:
            raise ValueError("Board dimensions must be positive integers.")

        self._height: int = height
        self._width: int = width

        self._board: List[List[CellState]] = [
            [CellState.EMPTY for _ in range(width)] for _ in range(height)
        ]

        self._current_player: Player = first_player
        self._is_game_over: bool = False
        self._winner: Optional[Player] = None
        self._move_count: int = 0

    # ---- публичные геттеры для обёрток ----

    @property
    def height(self) -> int:
        return self._height

    @property
    def width(self) -> int:
        return self._width

    @property
    def current_player(self) -> Player:
        return self._current_player

    @property
    def is_game_over(self) -> bool:
        return self._is_game_over

    @property
    def winner(self) -> Optional[Player]:
        return self._winner

    # ---- основной API ядра ----

    def play(
        self,
        row: int,
        col: int,
        neighbors_fn: Callable[[int, int], Iterable[Coordinate]],
    ) -> None:
        """
        Выполнить ход текущего игрока в клетку (row, col).

        neighbors_fn — функция, которая возвращает соседей для данной клетки
        в конкретной координатной системе (axial / offset и т.п.).
        """
        if self._is_game_over:
            raise RuntimeError("Game is already over. No further moves are allowed.")

        if not self._is_on_board(row, col):
            raise ValueError(f"Cell ({row}, {col}) is out of board bounds.")

        if self._board[row][col] is not CellState.EMPTY:
            raise ValueError(f"Cell ({row}, {col}) is already occupied.")

        # Ставим камень
        self._board[row][col] = CellState.from_player(self._current_player)
        self._move_count += 1

        # Проверяем победу
        if self._check_winner(self._current_player, neighbors_fn):
            self._is_game_over = True
            self._winner = self._current_player
            return

        # Теоретически ничья невозможна, но ставим защиту
        if self._move_count == self._height * self._width:
            self._is_game_over = True
            self._winner = None
            return

        # Переход хода
        self._current_player = self._current_player.other()

    def legal_moves(self) -> List[Coordinate]:
        """
        Все доступные ходы (пустые клетки).
        Если игра завершена — пустой список.
        """
        if self._is_game_over:
            return []

        moves: List[Coordinate] = []
        for r in range(self._height):
            for c in range(self._width):
                if self._board[r][c] is CellState.EMPTY:
                    moves.append((r, c))
        return moves

    def cell_state(self, row: int, col: int) -> CellState:
        if not self._is_on_board(row, col):
            raise ValueError(f"Cell ({row}, {col}) is out of board bounds.")
        return self._board[row][col]

    # ---- логика победы, завязанная на neighbors_fn ----

    def _check_winner(
        self,
        player: Player,
        neighbors_fn: Callable[[int, int], Iterable[Coordinate]],
    ) -> bool:
        """
        Проверка, связал ли игрок свои стороны.
        Использует BFS, полагаясь на neighbors_fn для топологии.
        """
        target_state = CellState.from_player(player)

        if player is Player.WHITE:
            # Стартовые клетки — левая колонка (col == 0)
            start_cells = [
                (r, 0)
                for r in range(self._height)
                if self._board[r][0] is target_state
            ]
            if not start_cells:
                return False

            return self._bfs_reaches_opposite_side(
                start_cells=start_cells,
                target_state=target_state,
                neighbors_fn=neighbors_fn,
                is_target=lambda rr, cc: cc == self._width - 1,
            )

        else:  # Player.BLACK
            # Стартовые клетки — верхняя строка (row == 0)
            start_cells = [
                (0, c)
                for c in range(self._width)
                if self._board[0][c] is target_state
            ]
            if not start_cells:
                return False

            return self._bfs_reaches_opposite_side(
                start_cells=start_cells,
                target_state=target_state,
                neighbors_fn=neighbors_fn,
                is_target=lambda rr, cc: rr == self._height - 1,
            )

    def _bfs_reaches_opposite_side(
        self,
        start_cells: Iterable[Coordinate],
        target_state: CellState,
        neighbors_fn: Callable[[int, int], Iterable[Coordinate]],
        is_target,
    ) -> bool:
        from collections import deque

        visited = [
            [False for _ in range(self._width)]
            for _ in range(self._height)
        ]

        queue = deque()
        for r, c in start_cells:
            queue.append((r, c))
            visited[r][c] = True

        while queue:
            r, c = queue.popleft()

            if is_target(r, c):
                return True

            for nr, nc in neighbors_fn(r, c):
                if not self._is_on_board(nr, nc):
                    continue
                if visited[nr][nc]:
                    continue
                if self._board[nr][nc] is not target_state:
                    continue
                visited[nr][nc] = True
                queue.append((nr, nc))

        return False

    # ---- вспомогательные методы ----

    def _is_on_board(self, row: int, col: int) -> bool:
        return 0 <= row < self._height and 0 <= col < self._width

    def to_pretty_string(self) -> str:
        """
        Простое текстовое представление доски:
          . — пусто
          W — WHITE
          B — BLACK
        С небольшим смещением для визуализации гекса.
        """
        symbols = {
            CellState.EMPTY: ".",
            CellState.WHITE: "W",
            CellState.BLACK: "B",
        }
        lines = []
        for r in range(self._height):
            indent = " " * r
            row_str = " ".join(symbols[self._board[r][c]] for c in range(self._width))
            lines.append(indent + row_str)
        return "\n".join(lines)


# ============================================================
# OFFSET-РЕАЛИЗАЦИЯ (КЛАССИЧЕСКАЯ МАТРИЦА row/col)
# ============================================================

class OffsetHexBoard:
    """
    Реализация доски Hex, где мы трактуем (row, col) как "offset"-координаты.
    Соседние клетки задаются шаблоном:

        (r-1, c)     # север
        (r+1, c)     # юг
        (r,   c-1)   # запад
        (r,   c+1)   # восток
        (r-1, c+1)   # северо-восток
        (r+1, c-1)   # юго-запад

    Это ровно то, что обычно используют для Hex на прямоугольной матрице.
    """

    def __init__(self, height: int, width: int, first_player: Player = Player.WHITE) -> None:
        self._core = _HexBoardCore(height=height, width=width, first_player=first_player)

    # --- публичное API ---

    @property
    def height(self) -> int:
        return self._core.height

    @property
    def width(self) -> int:
        return self._core.width

    @property
    def current_player(self) -> Player:
        return self._core.current_player

    @property
    def is_game_over(self) -> bool:
        return self._core.is_game_over

    @property
    def winner(self) -> Optional[Player]:
        return self._core.winner

    def play(self, row: int, col: int) -> None:
        self._core.play(row=row, col=col, neighbors_fn=self.neighbors)

    def legal_moves(self) -> List[Coordinate]:
        return self._core.legal_moves()

    def cell_state(self, row: int, col: int) -> CellState:
        return self._core.cell_state(row, col)

    def neighbors(self, row: int, col: int) -> List[Coordinate]:
        """
        Соседи в offset-топологии.
        """
        candidates = [
            (row - 1, col),     # N
            (row + 1, col),     # S
            (row, col - 1),     # W
            (row, col + 1),     # E
            (row - 1, col + 1), # NE
            (row + 1, col - 1), # SW
        ]

        return [
            (r, c)
            for (r, c) in candidates
            if 0 <= r < self.height and 0 <= c < self.width
        ]

    def __str__(self) -> str:
        return self._core.to_pretty_string()


# ============================================================
# AXIAL-РЕАЛИЗАЦИЯ (КОГДА ИНТЕРПРЕТИРУЕМ row/col КАК q/r)
# ============================================================

class AxialHexBoard:
    """
    Реализация доски Hex, где (row, col) интерпретируются как axial-координаты (q, r),
    но внешнее API полностью совпадает: мы по-прежнему работаем с (row, col).

    Отличие — в способе вычисления соседей: мы используем axial-смещения.
    Это позволит позже сравнивать:
      - offset-реализацию,
      - axial-реализацию,
      - и их влияние на алгоритмы ИИ (MCTS, NN и т.д.).
    """

    def __init__(self, height: int, width: int, first_player: Player = Player.WHITE) -> None:
        self._core = _HexBoardCore(height=height, width=width, first_player=first_player)

    # --- публичное API ---

    @property
    def height(self) -> int:
        return self._core.height

    @property
    def width(self) -> int:
        return self._core.width

    @property
    def current_player(self) -> Player:
        return self._core.current_player

    @property
    def is_game_over(self) -> bool:
        return self._core.is_game_over

    @property
    def winner(self) -> Optional[Player]:
        return self._core.winner

    def play(self, row: int, col: int) -> None:
        self._core.play(row=row, col=col, neighbors_fn=self.neighbors)

    def legal_moves(self) -> List[Coordinate]:
        return self._core.legal_moves()

    def cell_state(self, row: int, col: int) -> CellState:
        return self._core.cell_state(row, col)

    def neighbors(self, row: int, col: int) -> List[Coordinate]:
        """
        Соседи, вычисленные как axial-координаты.

        Интерпретируем:
          q = col
          r = row

        Стандартные axial-смещения (q, r):
          (+1,  0)
          (-1,  0)
          ( 0, +1)
          ( 0, -1)
          (+1, -1)
          (-1, +1)

        Затем обратно маппим (q, r) -> (row, col) как:
          row = r
          col = q
        """
        q, r = col, row

        axial_neighbors = [
            (q + 1, r),     # E
            (q - 1, r),     # W
            (q, r + 1),     # SE
            (q, r - 1),     # NW
            (q + 1, r - 1), # NE
            (q - 1, r + 1), # SW
        ]

        result: List[Coordinate] = []
        for nq, nr in axial_neighbors:
            rr = nr
            cc = nq
            if 0 <= rr < self.height and 0 <= cc < self.width:
                result.append((rr, cc))
        return result

    def __str__(self) -> str:
        return self._core.to_pretty_string()
