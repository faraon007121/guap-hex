# train_gnn_value.py
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import List, NamedTuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import config
from ai.agent.common_agents import HexBoardProtocol
from ai.agent.mcts_agent import MCTSAgent
from ai.gnn.gnn_value import HexGNNValueNet
from hex.gnn_encoding import encode_board_as_graph
from hex.hex_board import OffsetHexBoard, Player


# ==========================
# Конфиг обучения
# ==========================

@dataclass
class TrainConfig:
    board_height: int
    board_width: int

    hidden_dim: int
    num_layers: int
    num_node_features: int = 3  # [is_ours, is_theirs, is_empty]

    batch_size: int = 64
    num_epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # параметры генерации self-play
    self_play_games: int = 50  # сколько игр сгенерировать
    mcts_simulations_per_move: int = 200  # сколько симуляций на ход в self-play


# ==========================
# Формат одного примера
# ==========================

class HexValueExample(NamedTuple):
    """
    Один обучающий пример для value-сети.

    board       — состояние доски в некоторый момент партии
    perspective — игрок, от чьего лица оцениваем позицию
    value       — целевое значение ∈ [-1, 1]:
                  +1  → позиция выигрышна для perspective
                  -1  → проигрышна
    """
    board: HexBoardProtocol
    perspective: Player
    value: float
    ply: int


# ==========================
# Dataset поверх HexBoard + GNN encoding
# ==========================

class HexValueDataset(Dataset):
    """
    Превращает список HexValueExample в тензоры:
      x:      [N, F]
      adj:    [N, N]
      player: [2]
      target: scalar ∈ [-1, 1]

    DataLoader уже соберёт это в батчи:
      x_batch:      [B, N, F]
      adj_batch:    [B, N, N]
      player_batch: [B, 2]
      target_batch: [B]
    """

    def __init__(self, examples: List[HexValueExample]) -> None:
        self._examples = examples

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int):
        ex = self._examples[idx]

        x, adj, player_vec = encode_board_as_graph(
            board=ex.board,
            perspective=ex.perspective,
        )
        # x: [1, N, F], adj: [1, N, N], player_vec: [1, 2]
        x = x.squeeze(0)  # [N, F]
        adj = adj.squeeze(0)  # [N, N]
        player_vec = player_vec.squeeze(0)  # [2]

        target = torch.tensor(ex.value, dtype=torch.float32)  # scalar
        ply = torch.tensor(ex.ply, dtype=torch.int32)

        return x, adj, player_vec, target, ply


# ==========================
# Генерация self-play датасета
# ==========================

def generate_self_play_examples(cfg: TrainConfig, games: int) -> List[HexValueExample]:
    """
    Генерируем self-play партии MCTS vs MCTS и на их основе
    строим обучающие примеры для value-сети.

    Схема:
      - Для каждой партии:
          * создаём новую доску OffsetHexBoard;
          * два агента MCTSAgent (BLACK и WHITE — одинаковые параметры);
          * на каждом ходу:
              - сохраняем snapshot доски (deepcopy) и current_player как perspective;
              - выбираем ход через MCTS, делаем его.
          * после завершения:
              - winner = board.winner;
              - для каждого snapshot:
                    value = +1, если winner == perspective, иначе -1.
    """
    examples: List[HexValueExample] = []
    # пример: берём только позиции после середины партии
    max_ply = cfg.board_height * cfg.board_width
    min_ply = int(max_ply * 0.5)  # вторая половина партии

    for g in range(games):
        board = OffsetHexBoard(
            height=cfg.board_height,
            width=cfg.board_width,
            first_player=Player.BLACK,
        )

        black_agent = MCTSAgent(simulations_per_move=cfg.mcts_simulations_per_move)
        white_agent = MCTSAgent(simulations_per_move=cfg.mcts_simulations_per_move)

        # позиции текущей партии: список (snapshot_board, perspective)
        positions: List[tuple[HexBoardProtocol, Player, int]] = []
        ply = 0

        # играем партию
        while not board.is_game_over:
            current = board.current_player
            # выбираем агента по цвету
            agent = black_agent if current is Player.BLACK else white_agent

            # сохраняем snapshot и perspective
            snapshot = copy.deepcopy(board)
            positions.append((snapshot, current, ply))

            move = agent.select_move(board)
            if move is None:
                break
            r, c = move
            board.play(r, c)
            ply += 1

        winner = board.winner
        if winner is None:
            # вдруг (теоретически не должно быть), просто пропускаем партию
            continue

        # конвертируем позиции партии в примеры
        for snapshot_board, perspective, ply in positions:
            if ply < min_ply:
                continue
            value = 1.0 if winner is perspective else -1.0
            examples.append(
                HexValueExample(
                    board=snapshot_board,
                    perspective=perspective,
                    value=value,
                    ply=ply
                )
            )

        print(f"Self-play game {g + 1}/{games} generated, positions: {len(positions)}")

    debug_ex = examples[0]
    print(f"[DEBUG] Sample ex: perspective={debug_ex.perspective}, value={debug_ex.value}")
    return examples


# обёртка над старым API, чтобы train_path/val_path можно было игнорировать
def load_examples(path: str, cfg: TrainConfig, is_val: bool = False) -> List[HexValueExample]:
    """
    В этой версии мы не читаем данные с диска, а генерируем self-play на лету.

    При желании можно заменить на:
      - чтение .pkl/.json с уже сохранёнными примерами,
      - или комбинированный режим (часть сгенерить, часть догрузить).
    """
    # для простоты: одинаковое количество игр для train и val,
    # но можно разделить: cfg.self_play_games_train / _val
    num_games = cfg.self_play_games // 5 if is_val else cfg.self_play_games
    print(f"Generating {num_games} self-play games for {'val' if is_val else 'train'}...")
    return generate_self_play_examples(cfg, games=num_games)


# ==========================
# Функции обучения / валидации
# ==========================

def train_one_epoch(
        model: HexGNNValueNet,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    num_batches = 0

    for x, adj, player_vec, target, ply in loader:
        x = x.to(device)
        adj = adj.to(device)
        player_vec = player_vec.to(device)
        target = target.to(device)

        optimizer.zero_grad()
        pred = model(x, adj, player_vec)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(1, num_batches)


@torch.no_grad()
def eval_one_epoch(
        model: HexGNNValueNet,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        cfg: TrainConfig,
) -> tuple[float, float, float]:
    all_preds = []
    all_targets = []
    model.eval()
    running_loss = 0.0
    running_mae = 0.0
    running_sign_correct = 0.0
    num_samples = 0
    num_batches = 0

    # debug по фазам: early/mid/late
    phase_stats = {
        "early": {"loss": 0.0, "mae": 0.0, "correct": 0, "count": 0},
        "mid": {"loss": 0.0, "mae": 0.0, "correct": 0, "count": 0},
        "late": {"loss": 0.0, "mae": 0.0, "correct": 0, "count": 0},
    }

    for x, adj, player_vec, target, ply in loader:
        x = x.to(device)
        adj = adj.to(device)
        player_vec = player_vec.to(device)
        target = target.to(device)
        ply = ply.to(device)

        pred = model(x, adj, player_vec)
        loss = criterion(pred, target)
        mae = torch.mean(torch.abs(pred - target)).item()

        pred_sign = torch.sign(pred)
        target_sign = torch.sign(target)

        all_preds.append(pred.detach().cpu())
        all_targets.append(target.detach().cpu())

        mask = (target_sign != 0)
        correct = (pred_sign == target_sign) & mask
        sign_acc_batch = correct.float().sum().item()
        valid_batch = mask.float().sum().item()

        running_loss += loss.item()
        running_mae += mae
        num_batches += 1
        running_sign_correct += sign_acc_batch
        num_samples += valid_batch

        # === распределяем по фазам ===
        # грубый пример: делим по ply (нужно знать макс. длину партии)
        # допустим, макс. ходы ~ board_height * board_width
        # можно поделить на трети:
        max_ply = cfg.board_height * cfg.board_width
        ply_norm = ply.float() / max_ply  # [B]

        for phase_name, (low, high) in {
            "early": (0.0, 1 / 3),
            "mid": (1 / 3, 2 / 3),
            "late": (2 / 3, 1.0 + 1e-6),
        }.items():
            phase_mask = (ply_norm >= low) & (ply_norm < high) & mask
            count = phase_mask.float().sum().item()
            if count == 0:
                continue

            phase_loss = loss.item()
            phase_mae = mae
            phase_correct = ((pred_sign == target_sign) & phase_mask).float().sum().item()

            phase_stats[phase_name]["loss"] += phase_loss
            phase_stats[phase_name]["mae"] += phase_mae
            phase_stats[phase_name]["correct"] += phase_correct
            phase_stats[phase_name]["count"] += count

    avg_loss = running_loss / max(1, num_batches)
    avg_mae = running_mae / max(1, num_batches)
    sign_acc = (running_sign_correct / num_samples) if num_samples > 0 else 0.0

    all_preds = torch.cat(all_preds)  # [N]
    all_targets = torch.cat(all_targets)  # [N]

    print(
        f"[DEBUG] pred mean={all_preds.mean():.3f}, "
        f"pred std={all_preds.std():.3f}, "
        f"target mean={all_targets.mean():.3f}"
    )

    # отладочный вывод по фазам
    for phase_name, st in phase_stats.items():
        if st["count"] == 0:
            continue
        phase_loss = st["loss"] / max(1, num_batches)  # грубо
        phase_mae = st["mae"] / max(1, num_batches)
        phase_acc = st["correct"] / st["count"]
        print(
            f"[DEBUG][{phase_name}] loss={phase_loss:.4f}, "
            f"MAE={phase_mae:.4f}, sign_acc={phase_acc:.3f}, "
            f"count={st['count']}"
        )

    return avg_loss, avg_mae, sign_acc


# ==========================
# Основная функция обучения
# ==========================

def train_gnn_value(cfg: TrainConfig) -> HexGNNValueNet:

    device = torch.device(cfg.device)
    print(f"[train_gnn_value] Using device: {device}")

    # -----------------------------------------
    # 2. Генерируем self-play примеры
    # -----------------------------------------
    print(f"[train_gnn_value] Generating self-play examples: "
          f"{cfg.self_play_games} games on {cfg.board_height}x{cfg.board_width} board...")
    all_examples = generate_self_play_examples(cfg, games=cfg.self_play_games)
    values = [ex.value for ex in all_examples]
    cnt = Counter(values)
    total = len(values)
    print(f"[DEBUG] Targets distribution: {cnt}, "
          f"p(+1)={cnt.get(1.0, 0) / total:.3f}, p(-1)={cnt.get(-1.0, 0) / total:.3f}")

    if not all_examples:
        raise RuntimeError("No self-play examples generated — nothing to train on.")

    # -----------------------------------------
    # 3. Делим на train/val
    # -----------------------------------------
    import random
    random.shuffle(all_examples)

    split_idx = int(0.8 * len(all_examples))  # 80/20 split
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]

    print(f"[train_gnn_value] Total examples: {len(all_examples)} "
          f"(train: {len(train_examples)}, val: {len(val_examples)})")

    train_dataset = HexValueDataset(train_examples)
    val_dataset = HexValueDataset(val_examples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    # -----------------------------------------
    # 4. Создаём модель
    # -----------------------------------------
    model = HexGNNValueNet(
        num_node_features=cfg.num_node_features,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        player_dim=2,
    ).to(device)

    # -----------------------------------------
    # 5. Лосс и оптимизатор
    # -----------------------------------------
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    print(f"[train_gnn_value] Start training for {cfg.num_epochs} epochs")

    # -----------------------------------------
    # 6. Цикл обучения
    # -----------------------------------------
    best_val_loss = float("inf")

    for epoch in range(1, cfg.num_epochs + 1):
        # train
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        # val
        val_loss, val_mae, val_sign_acc = eval_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            cfg=cfg
        )

        msg = (
            f"[Epoch {epoch:03d}/{cfg.num_epochs}] "
            f"train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f}, "
            f"val MAE={val_mae:.4f}, "
            f"val sign_acc={val_sign_acc:.3f}"
        )
        print(msg)

        # при желании можно сохранять лучший чекпоинт
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "hex_gnn_value_weights.pt")

    return model
