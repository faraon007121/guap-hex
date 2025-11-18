from __future__ import annotations

import time
from typing import Dict, Any

import torch

from ai.agent.common_agents import RandomAgent, evaluate_agents
from ai.agent.mcts_agent import MCTSAgent
from ai.agent.mcts_gnn_agent import GnnMCTSAgent
from ai.gnn.gnn_value import HexGNNValueNet
from ai.gnn.train_gnn_value import TrainConfig, train_gnn_value
from hex.hex_board import OffsetHexBoard


def main():
    print(torch.__version__)
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no device")
    # ==========================
    # 1. Обучаем value-GNN на self-play
    # ==========================
    cfg = TrainConfig(
        board_height=7,
        board_width=7,
        self_play_games=100,
        mcts_simulations_per_move=32,
        num_epochs=10,
        batch_size=32,
        hidden_dim=32,
        num_layers=3
    )
    run_gnn_mcts_experiment(cfg, 10, 64, 64)


def run_gnn_mcts_experiment(cfg: TrainConfig, eval_games: int, mcts_simulations_per_move: int,
                            gnn_mcts_simulations_per_move: int):
    results: Dict[str, Any] = {}

    print("=== ШАГ 1: Обучаем GNN value-модель на self-play MCTS vs MCTS ===")
    time_before_train = time.perf_counter()
    model = train_gnn_value(cfg=cfg)
    torch.save(model.state_dict(), "hex_gnn_value_weights.pt")
    print(f"[train_gnn_value] Training finished. "
          f"Final model saved to hex_gnn_value_weights.pt")
    time_after_train = time.perf_counter()
    train_time = time_after_train - time_before_train
    print(f"Время обучения: {train_time:.4f} сек")

    # ==========================

    # 2. Загружаем обученную модель
    # ==========================
    device = torch.device(cfg.device)
    state_dict = torch.load("hex_gnn_value_weights.pt", map_location=device, weights_only=True)

    gnn = HexGNNValueNet(
        num_node_features=cfg.num_node_features,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        player_dim=2,
    ).to(device)
    gnn.load_state_dict(state_dict)
    gnn.eval()

    # ==========================
    # 3. Создаём агентов
    # ==========================

    # Базовый MCTS-агент
    baseline_mcts = MCTSAgent(
        simulations_per_move=mcts_simulations_per_move,
    )

    # GNN+MCTS-агент (оценивает листья через value-сеть)
    gnn_mcts_agent = GnnMCTSAgent(
        gnn=gnn,
        simulations_per_move=gnn_mcts_simulations_per_move,
        device=str(device),
    )

    print("\n=== ШАГ 2: Мини-турнир GNN+MCTS vs MCTS ===")
    time_before_mcts_tournament = time.perf_counter()
    mcts_black_wr, mcts_white_wr = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=baseline_mcts,
        board_cls=OffsetHexBoard,
        swap_colors=True,  # меняем цвета, чтобы избежать перекоса первого хода
    )
    time_after_mcts_tournament = time.perf_counter()
    mcts_tournament_time = time_after_mcts_tournament - time_before_mcts_tournament
    print(f"Время турнира с MCTS: {mcts_tournament_time:.4f} сек")
    print(f"GNN+MCTS vs MCTS → "
          f"WHITE win-rate={mcts_white_wr:.3f}, BLACK win-rate={mcts_black_wr:.3f}")

    print("\n=== ШАГ 3: Мини-турнир GNN+MCTS vs Random Agent ===")
    time_before_random_tournament = time.perf_counter()
    random_white_wr, random_black_wr = evaluate_agents(
        games=20,
        board_size=(cfg.board_height, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=RandomAgent(),
        board_cls=OffsetHexBoard,
        swap_colors=True,  # меняем цвета, чтобы избежать перекоса первого хода
    )
    time_after_random_tournament = time.perf_counter()
    random_tournament_time = time_after_random_tournament - time_before_random_tournament
    print(f"Время турнира с Random agent: {random_tournament_time:.4f} сек")
    print(f"GNN+MCTS vs Random Agent → "
          f"WHITE win-rate={random_white_wr:.3f}, BLACK win-rate={random_black_wr:.3f}")

    results["config"] = {
        "board_height": cfg.board_height,
        "board_width": cfg.board_width,
        "self_play_games": cfg.self_play_games,
        "mcts_simulations_per_move": cfg.mcts_simulations_per_move,
        "num_epochs": cfg.num_epochs,
        "batch_size": cfg.batch_size,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
    }
    results["eval_games"] = eval_games
    results["train_time_sec"] = train_time
    results["winrate_vs_random"] = random_white_wr
    results["winrate_vs_mcts"] = mcts_white_wr
    results["tournament_time_vs_random"] = random_tournament_time
    results["tournament_time_vs_mcts"] = mcts_tournament_time
    return results


if __name__ == "__main__":
    main()
