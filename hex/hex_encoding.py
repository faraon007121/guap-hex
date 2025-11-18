from typing import Tuple
import torch

from hex_board import OffsetHexBoard, Player, CellState


class Gao2017Encoder:
    """
    Кодировщик состояния Hex в формат входа DCNN по мотивам Gao et al. (2017).

    Делает из доски тензор [C, H+4, W+4].
    (Пока можно начать с упрощённых фич, потом расширить до "полных 9".)
    """

    def __init__(self, board_size: Tuple[int, int]) -> None:
        self.height, self.width = board_size

    @property
    def num_planes(self) -> int:
        # пока простой вариант: 4 канала
        return 4

    def encode(self, board: OffsetHexBoard, perspective: Player) -> torch.Tensor:
        """
        Преобразует текущее состояние board в тензор [C, H+4, W+4]
        с точки зрения заданного игрока (perspective).
        """
        H, W = self.height, self.width
        C = self.num_planes

        # базовый тензор без паддинга: [C, H, W]
        x = torch.zeros((C, H, W), dtype=torch.float32)

        # 0: камни "нас"
        # 1: камни оппонента
        # 2: пустые клетки
        # 3: "side to move" (все 1, если сейчас ход за perspective, иначе 0)
        for r in range(H):
            for c in range(W):
                cell = board.cell_state(r, c)
                if cell is CellState.EMPTY:
                    x[2, r, c] = 1.0
                else:
                    is_perspective = (
                        (cell is CellState.from_player(perspective))
                    )
                    if is_perspective:
                        x[0, r, c] = 1.0
                    else:
                        x[1, r, c] = 1.0

        if board.current_player == perspective:
            x[3, :, :] = 1.0

        # добавляем паддинг по 2 клетки с каждой стороны: [C, H+4, W+4]
        x_padded = torch.zeros((C, H + 4, W + 4), dtype=torch.float32)
        x_padded[:, 2:2 + H, 2:2 + W] = x

        return x_padded
