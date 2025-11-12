from __future__ import annotations

from typing import List, Optional, Tuple, Iterable

import numpy as np

Color = int  # 0 = Black (соединяет left↔right), 1 = White (top↔bottom)


class HexBoard:
    """
    Минимальный, но практичный класс состояния игры Hex.

    Представление действий:
      - action: int в диапазоне [0, size*size)
      - rc:     (row, col), 0-индексация
      - gtp:    'A1', 'B3', ... (буквы без пропуска 'I', как в MoHex)

    Основные возможности:
      - reset(), copy(), clone()
      - current_player(), legal_actions(), is_legal(a)
      - apply_action(a), undo()
      - is_terminal(), winner()
      - neighbors(r, c)
      - action_to_rc(a), rc_to_action(r, c)
      - to_gtp(r, c), from_gtp(s)
      - to_tensor() → np.ndarray[3, size, size] (B, W, player-to-move)

    Замечания по производительности:
      - Проверка победы реализована через BFS/DFS; для 11×11/13×13 достаточно быстра.
      - Если понадобится ускорение под массовый self-play, можно заменить на incremental DSU.
    """

    __slots__ = (
        "size", "board", "to_play", "_winner", "_history", "_gtp_cols"
    )

    def __init__(self, size: int = 13):
        if size < 1 or size > 26:
            raise ValueError("size must be in [1, 26]")
        self.size: int = size
        self._gtp_cols: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:size]
        self.reset()

    # ---------- базовые операции ----------
    def reset(self) -> None:
        self.board: List[int] = [-1] * (self.size * self.size)  # -1=empty, 0=Black, 1=White
        self.to_play: Color = 0
        self._winner: Optional[Color] = None
        self._history: List[int] = []  # стек действий (для undo)

    def copy(self) -> "HexBoard":
        return self.clone()

    def clone(self) -> "HexBoard":
        nb = HexBoard(self.size)
        nb.board = self.board.copy()
        nb.to_play = self.to_play
        nb._winner = self._winner
        nb._history = self._history.copy()
        return nb

    # ---------- утилиты координат ----------
    def action_to_rc(self, a: int) -> Tuple[int, int]:
        if not (0 <= a < self.size * self.size):
            raise ValueError("action out of range")
        return divmod(a, self.size)

    def rc_to_action(self, r: int, c: int) -> int:
        if not (0 <= r < self.size and 0 <= c < self.size):
            raise ValueError("rc out of range")
        return r * self.size + c

    def to_gtp(self, r: int, c: int) -> str:
        return f"{self._gtp_cols[c]}{r + 1}"

    def from_gtp(self, s: str) -> Tuple[int, int]:
        if not s:
            raise ValueError("empty GTP coord")
        col_char = s[0].upper()
        if col_char not in self._gtp_cols:
            raise ValueError(f"invalid GTP col: {col_char}")
        c = self._gtp_cols.index(col_char)
        try:
            r = int(s[1:]) - 1
        except Exception as e:
            raise ValueError(f"invalid GTP row in {s}") from e
        if not (0 <= r < self.size):
            raise ValueError(f"GTP row out of range in {s}")
        return r, c

    # ---------- статус хода/партии ----------
    def current_player(self) -> Color:
        return self.to_play

    def is_terminal(self) -> bool:
        if self._winner is not None:
            return True
        # быстрая проверка: если нет пустых — партия точно завершена (в Hex ничьих нет)
        if all(v != -1 for v in self.board):
            # на всякий случай вычислим победителя
            self._winner = self._detect_winner()
            return True
        return False

    def winner(self) -> Optional[Color]:
        if self._winner is None:
            self._winner = self._detect_winner()
        return self._winner

    # ---------- ходы ----------
    def legal_actions(self) -> List[int]:
        if self._winner is not None:
            return []
        return [i for i, v in enumerate(self.board) if v == -1]

    def is_legal(self, a: int) -> bool:
        return 0 <= a < self.size * self.size and self.board[a] == -1 and self._winner is None

    def apply_action(self, a: int) -> None:
        if not self.is_legal(a):
            raise ValueError("illegal move")
        self.board[a] = self.to_play
        self._history.append(a)
        # смена игрока
        self.to_play ^= 1
        # проверка победы
        w = self._detect_winner_fast_lastmove(a)
        if w is not None:
            self._winner = w

    def undo(self) -> None:
        if not self._history:
            return
        # отменяем последний ход
        last = self._history.pop()
        self.to_play ^= 1
        self.board[last] = -1
        # сбрасываем победителя; пересчёт по требованию (лениво)
        self._winner = None

    # ---------- соседство ----------
    def neighbors(self, r: int, c: int) -> Iterable[Tuple[int, int]]:
        # шестигранные соседи на квадратной сетке:
        # (-1, 0), (-1, +1), (0, -1), (0, +1), (+1, -1), (+1, 0)
        if r > 0:
            yield r - 1, c
            if c + 1 < self.size:
                yield r - 1, c + 1
        if c > 0:
            yield r, c - 1
        if c + 1 < self.size:
            yield r, c + 1
        if r + 1 < self.size:
            if c > 0:
                yield r + 1, c - 1
            yield r + 1, c

    # ---------- представления ----------
    def to_tensor(self) -> np.ndarray:
        """
        Возвращает (3, size, size):
          ch0: камни Black (0/1)
          ch1: камни White (0/1)
          ch2: плоскость текущего игрока (вся заполнена 1.0, если ходит Black; иначе 0.0)
        """
        s = self.size
        out = np.zeros((3, s, s), dtype=np.float32)
        # заполняем камни
        for idx, v in enumerate(self.board):
            if v == -1:
                continue
            r, c = divmod(idx, s)
            out[v, r, c] = 1.0
        # плоскость текущего игрока
        out[2, :, :] = 1.0 if self.to_play == 0 else 0.0
        return out

    def move_history(self) -> List[int]:
        return self._history.copy()

    # ---------- приватные помощники ----------
    def _detect_winner_fast_lastmove(self, last_action: int) -> Optional[Color]:
        """
        Быстрый путь: после хода цвета c достаточно проверить соединение для c.
        Это всё равно BFS/DFS, но только для одного цвета.
        """
        r, c = self.action_to_rc(last_action)
        color = self.board[last_action]
        if color not in (0, 1):
            return None
        if color == 0:
            # Black: left -> right
            if self._has_connection_black():
                return 0
        else:
            # White: top -> bottom
            if self._has_connection_white():
                return 1
        return None

    def _detect_winner(self) -> Optional[Color]:
        if self._has_connection_black():
            return 0
        if self._has_connection_white():
            return 1
        return None

    def _has_connection_black(self) -> bool:
        # цель: есть ли путь из любого (r,0) с камнем Black до любой клетки колонки (r, size-1)
        from collections import deque
        s = self.size
        seen = [[False] * s for _ in range(s)]
        q = deque()
        # стартовые клетки — левая граница
        for r in range(s):
            a = self.rc_to_action(r, 0)
            if self.board[a] == 0:
                q.append((r, 0))
                seen[r][0] = True
        target_col = s - 1
        while q:
            r, c = q.popleft()
            if c == target_col:
                return True
            for rr, cc in self.neighbors(r, c):
                if not seen[rr][cc] and self.board[self.rc_to_action(rr, cc)] == 0:
                    seen[rr][cc] = True
                    q.append((rr, cc))
        return False

    def _has_connection_white(self) -> bool:
        # цель: есть ли путь из любой (0,c) с камнем White до любой клетки строки (size-1, c)
        from collections import deque
        s = self.size
        seen = [[False] * s for _ in range(s)]
        q = deque()
        # стартовые клетки — верхняя граница
        for c in range(s):
            a = self.rc_to_action(0, c)
            if self.board[a] == 1:
                q.append((0, c))
                seen[0][c] = True
        target_row = s - 1
        while q:
            r, c = q.popleft()
            if r == target_row:
                return True
            for rr, cc in self.neighbors(r, c):
                if not seen[rr][cc] and self.board[self.rc_to_action(rr, cc)] == 1:
                    seen[rr][cc] = True
                    q.append((rr, cc))
        return False

    # ---------- удобства для интеграции ----------
    def apply_gtp_move(self, color_char: str, gtp_move: str) -> None:
        """
        Применить ход, переданный в GTP-формате, принудительно задав цвет (для синхронизации с внешним движком).
        color_char: 'b'/'B' или 'w'/'W'
        """
        color = 0 if color_char.lower() == "b" else 1
        r, c = self.from_gtp(gtp_move)
        a = self.rc_to_action(r, c)
        if self._winner is not None:
            raise ValueError("game already ended")
        if self.board[a] != -1:
            raise ValueError("cell not empty")
        # выставляем камень указанного цвета и корректируем очередь хода
        self.board[a] = color
        self._history.append(a)
        # очередь хода двигаем к противоположному цвету от фактически сыгравшего
        self.to_play = color ^ 1
        # проверка победы
        w = self._detect_winner_fast_lastmove(a)
        if w is not None:
            self._winner = w

    def set_position_from_moves(self, size: int, moves: Iterable[Tuple[int, int, Color]]) -> None:
        """
        Инициализировать позицию списком кортежей (r, c, color).
        Полезно для тестов и воспроизведения позиций.
        """
        self.size = size
        self._gtp_cols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:size]
        self.reset()
        last_color = None
        for r, c, col in moves:
            a = self.rc_to_action(r, c)
            if self.board[a] != -1:
                raise ValueError("duplicate move")
            self.board[a] = col
            self._history.append(a)
            last_color = col
        # кто ходит следующий
        if last_color is None:
            self.to_play = 0
        else:
            self.to_play = last_color ^ 1
        self._winner = self._detect_winner()
