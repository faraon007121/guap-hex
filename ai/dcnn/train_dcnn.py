# train_dcnn.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, NamedTuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from hex.hex_board import OffsetHexBoard, Player
from hex.hex_encoding import Gao2017Encoder
from network import HexPolicyNet

Coordinate = Tuple[int, int]  # (row, col)


# ============================================================
# Конфигурация эксперимента
# ============================================================

@dataclass
class TrainConfig:
    board_height: int = 11
    board_width: int = 11
    depth_d: int = 8  # как в Gao: 8 слоев
    width_w: int = 128  # число фильтров
    batch_size: int = 128
    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0  # можно >0 в Linux
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Формат одного примера в датасете
# ============================================================

class HexExample(NamedTuple):
    """
    Один обучающий пример:
      - board: состояние игры (доска + чей ход внутри неё)
      - perspective: с точки зрения какого игрока кодируем (WHITE/BLACK)
      - move: ход в виде (row, col), который нужно предсказать
    """
    board: OffsetHexBoard
    perspective: Player
    move: Coordinate


# ============================================================
# Dataset поверх HexBoard + Encoder
# ============================================================

class HexPolicyDataset(Dataset):
    """
    Dataset, который:
      - хранит список HexExample;
      - при запросе __getitem__:
          * кодирует доску через Gao2017Encoder в тензор [C, H+4, W+4];
          * превращает ход (row, col) в индекс [0 .. H*W-1].
    """

    def __init__(self, examples: List[HexExample], encoder: Gao2017Encoder) -> None:
        self._examples = examples
        self._encoder = encoder
        self._H = encoder.height
        self._W = encoder.width

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int):
        ex = self._examples[idx]

        # x: [C, H+4, W+4]
        x = self._encoder.encode(ex.board, ex.perspective)

        # цель: индекс клетки в плоском массиве H*W
        row, col = ex.move
        target_index = row * self._W + col

        return x, target_index


# ============================================================
# Загрузка данных (заглушка)
# ============================================================

def load_examples(path: str, cfg: TrainConfig) -> List[HexExample]:
    """
    TODO:
      Здесь нужно реализовать загрузку датасета:
        - либо из self-play MoHex/своего агента;
        - либо из заранее сохранённых состояний.
      Важно:
        - board.height == cfg.board_height
        - board.width == cfg.board_width

    Сейчас — просто заглушка, чтобы скрипт был структурно полным.
    """
    raise NotImplementedError(
        "Реализуй load_examples(path, cfg) под свой формат данных "
        "(список HexExample: (board, perspective, move))."
    )


# ============================================================
# Вспомогательные функции
# ============================================================

def accuracy(pred_logits: torch.Tensor, target: torch.Tensor, top_k: int = 1) -> float:
    """
    Считает top-k accuracy:
      pred_logits: [B, H*W]
      target:      [B] (индексы ходов)
    """
    with torch.no_grad():
        # topk возвращает (values, indices) → [B, k]
        _, topk_indices = torch.topk(pred_logits, k=top_k, dim=1)
        # сравниваем каждую цель с любым из top-k предсказаний
        correct = (topk_indices == target.unsqueeze(1)).any(dim=1).float()
        return correct.mean().item()


# ============================================================
# Основной цикл обучения
# ============================================================

def train_dcnn(train_path: str, val_path: str | None = None, cfg: TrainConfig | None = None) -> None:
    if cfg is None:
        cfg = TrainConfig()

    device = torch.device(cfg.device)

    # 1. Создаём encoder
    encoder = Gao2017Encoder(board_size=(cfg.board_height, cfg.board_width))
    in_channels = encoder.num_planes

    # 2. Загружаем данные
    train_examples = load_examples(train_path, cfg)
    train_dataset = HexPolicyDataset(train_examples, encoder)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    if val_path is not None:
        val_examples = load_examples(val_path, cfg)
        val_dataset = HexPolicyDataset(val_examples, encoder)
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
    else:
        val_loader = None

    # 3. Модель
    model = HexPolicyNet(
        in_channels=in_channels,
        board_size=(cfg.board_height, cfg.board_width),
        depth_d=cfg.depth_d,
        width_w=cfg.width_w,
    ).to(device)

    # 4. Оптимизатор и функция потерь
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # 5. Цикл по эпохам
    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc_top1 = 0.0
        running_acc_top3 = 0.0
        num_batches = 0

        for batch_x, batch_y in train_loader:
            # batch_x: [B, C, H+4, W+4]
            # batch_y: [B]
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits, probs = model(batch_x)  # logits: [B, H*W]
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            # метрики
            acc1 = accuracy(logits, batch_y, top_k=1)
            acc3 = accuracy(logits, batch_y, top_k=3)

            running_loss += loss.item()
            running_acc_top1 += acc1
            running_acc_top3 += acc3
            num_batches += 1

        avg_loss = running_loss / max(1, num_batches)
        avg_acc1 = running_acc_top1 / max(1, num_batches)
        avg_acc3 = running_acc_top3 / max(1, num_batches)

        print(f"[Epoch {epoch}/{cfg.num_epochs}] "
              f"train loss={avg_loss:.4f}, "
              f"top-1 acc={avg_acc1:.4f}, "
              f"top-3 acc={avg_acc3:.4f}")

        # Валидация (если есть)
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_acc1 = 0.0
            val_acc3 = 0.0
            val_batches = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)

                    logits, _ = model(batch_x)
                    loss = criterion(logits, batch_y)

                    val_loss += loss.item()
                    val_acc1 += accuracy(logits, batch_y, top_k=1)
                    val_acc3 += accuracy(logits, batch_y, top_k=3)
                    val_batches += 1

            val_loss /= max(1, val_batches)
            val_acc1 /= max(1, val_batches)
            val_acc3 /= max(1, val_batches)

            print(f"           val   loss={val_loss:.4f}, "
                  f"top-1 acc={val_acc1:.4f}, "
                  f"top-3 acc={val_acc3:.4f}")

    # 6. Сохранение модели
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "in_channels": in_channels,
            "board_size": (cfg.board_height, cfg.board_width),
        },
        "hex_dcnn_policy.pt",
    )
    print("Модель сохранена в hex_dcnn_policy.pt")


# ============================================================
# Точка входа
# ============================================================

if __name__ == "__main__":
    # Пример вызова:
    #   python train_dcnn.py
    # дальше в коде можно жёстко прописать пути
    cfg = TrainConfig()

    # TODO: поменяй пути на свои
    train_dcnn(
        train_path="data/hex_train.pkl",
        val_path="data/hex_val.pkl",
        cfg=cfg,
    )
