from __future__ import annotations

import time
import matplotlib
import matplotlib.pyplot as plt
from dataclasses import replace
from typing import Dict, Any, List, Iterable, Tuple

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
    matplotlib.use("TkAgg")
    cfg = TrainConfig(
        board_height=7,
        board_width=7,
        self_play_games=100,
        mcts_simulations_per_move=32,
        num_epochs=20,
        batch_size=32,
        hidden_dim=32,
        num_layers=3,
        learning_rate=1e-3,
        weight_decay=1e-4
    )
    params = [100, 500, 1000, 5000]
    results = sweep_param(
        base_cfg=cfg,
        param_name="self_play_games",
        param_values=params,
        experiment_fn=run_gnn_mcts_experiment,
        exp_args=(100, 32, 32)
    )
    print("Result:")
    print(results)
    xs = [row["param_value"] for row in results]
    wr_random = [row["winrate_vs_random"] for row in results]
    wr_mcts = [row["winrate_vs_mcts"] for row in results]

    plt.figure()
    plt.plot(xs, wr_random, marker="o", label="GNN+MCTS vs Random")
    plt.plot(xs, wr_mcts, marker="o", label="GNN+MCTS vs MCTS")
    plt.xlabel("mcts_simulations_per_move")
    plt.ylabel("winrate")
    plt.title("Зависимость winrate от количества симуляций mcts при обучении")
    plt.legend()
    plt.grid(True)
    plt.show()


def sweep_param(
        base_cfg: TrainConfig,
        param_name: str,
        param_values: Iterable[Any],
        experiment_fn,
        exp_args: Tuple = (),
        exp_kwargs: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """
    Запускает серию экспериментов, меняя один параметр конфига.

    base_cfg      — исходный конфиг (dataclass TrainConfig)
    param_name    — имя поля в TrainConfig, которое хотим варьировать (строкой)
    param_values  — набор значений, которые будем подставлять
    experiment_fn — функция эксперимента, например run_gnn_mcts_experiment
    exp_args      — позиционные аргументы для experiment_fn (после cfg)
    exp_kwargs    — именованные аргументы для experiment_fn

    Возвращает список словарей:
      [
        { "param_name": ..., "param_value": ..., **result_from_experiment_fn },
        ...
      ]
    """
    if exp_kwargs is None:
        exp_kwargs = {}

    all_results: List[Dict[str, Any]] = []

    for v in param_values:
        print(f"\n===== SWEEP: {param_name} = {v} =====")
        # создаём копию cfg с подставленным значением
        cfg = replace(base_cfg, **{param_name: v})

        # запускаем эксперимент
        result: Dict[str, Any] = experiment_fn(cfg, *exp_args, **exp_kwargs)

        # оборачиваем результат мета-информацией
        row: Dict[str, Any] = {
            "param_name": param_name,
            "param_value": v,
        }
        row.update(result)
        print("Intermediate result:")
        print(row)
        all_results.append(row)

    return all_results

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
    mcts_white_wr, mcts_black_wr = evaluate_agents(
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
    random_agent = RandomAgent()
    time_before_random_tournament = time.perf_counter()
    random_white_wr, random_black_wr = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,  # меняем цвета, чтобы избежать перекоса первого хода
    )
    time_after_random_tournament = time.perf_counter()
    random_tournament_time = time_after_random_tournament - time_before_random_tournament
    print(f"Время турнира с Random agent: {random_tournament_time:.4f} сек")
    print(f"GNN+MCTS vs Random Agent → "
          f"WHITE win-rate={random_white_wr:.3f}, BLACK win-rate={random_black_wr:.3f}")

    mcts_divergence_winrate, random_divergence_winrate = gen_average_divergence_winrate(cfg, eval_games, gnn_mcts_agent,
                                                                                        random_agent, baseline_mcts)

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
    results["random_divergence_winrate"] = random_white_wr - random_divergence_winrate
    results["mcts_divergence_winrate"] = mcts_white_wr - mcts_divergence_winrate
    return results


def gen_average_divergence_winrate(cfg: TrainConfig, eval_games: int, gnn_mcts_agent: GnnMCTSAgent,
                                   random_agent: RandomAgent, mcts_agent: MCTSAgent):
    random_white_wr_1, random_black_wr_1 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height - 1, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    random_white_wr_2, random_black_wr_2 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 1, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    random_white_wr_3, random_black_wr_3 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width - 1),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    random_white_wr_4, random_black_wr_4 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width + 1),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    random_white_wr_5, random_black_wr_5 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 1, cfg.board_width + 1),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    random_white_wr_6, random_black_wr_6 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 2, cfg.board_width + 2),
        white_agent=gnn_mcts_agent,
        black_agent=random_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )

    mcts_white_wr_1, mcts_black_wr_1 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height - 1, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    mcts_white_wr_2, mcts_black_wr_2 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 1, cfg.board_width),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    mcts_white_wr_3, mcts_black_wr_3 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width - 1),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    mcts_white_wr_4, mcts_black_wr_4 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height, cfg.board_width + 1),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    mcts_white_wr_5, mcts_black_wr_5 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 1, cfg.board_width + 1),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )
    mcts_white_wr_6, mcts_black_wr_6 = evaluate_agents(
        games=eval_games,
        board_size=(cfg.board_height + 2, cfg.board_width + 2),
        white_agent=gnn_mcts_agent,
        black_agent=mcts_agent,
        board_cls=OffsetHexBoard,
        swap_colors=True,
    )

    random_average_winrate = (random_white_wr_1 + random_white_wr_2 + random_white_wr_3 +
                              random_white_wr_4 + random_white_wr_5 + random_white_wr_6) / 6
    mcts_average_winrate = (mcts_white_wr_1 + mcts_white_wr_2 + mcts_white_wr_3 +
                            mcts_white_wr_4 + mcts_white_wr_5 + mcts_white_wr_6) / 6
    print(f"Random average winrate: {random_average_winrate}")
    print(f"MCTS average winrate: {mcts_average_winrate}")
    return mcts_average_winrate, random_average_winrate


if __name__ == "__main__":
    main()
