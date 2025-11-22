import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

matplotlib.use("TkAgg")

paramNameWinrateMap = {
    "self_play_games": "График зависимости винрейта от количества игр самообучения",
    "mcts_simulations_per_move": "График зависимости винрейта от количества симуляций MCTS",
    "num_epochs": "График зависимости винрейта от количества эпох обучения",
    "learning_rate": "График зависимости винрейта от скорости обучения"
}
paramNameLearningTimeMap = {
    "self_play_games": "График зависимости времени обучения от количества игр самообучения",
    "mcts_simulations_per_move": "График зависимости времени обучения от количества симуляций MCTS",
    "num_epochs": "График зависимости времени обучения от количества эпох обучения",
    "learning_rate": "График зависимости времени обучения от скорости обучения"
}
paramNameMap = {
    "self_play_games": "Количество игр самообучения",
    "mcts_simulations_per_move": "Количество симуляций MCTS",
    "num_epochs": "Количество эпох обучения",
    "learning_rate": "Скорость обучения"
}


# ---------- Utility to load experiment ----------
def load_experiment(path: str):
    with open(path, "r") as f:
        return json.load(f)


# ---------- Smooth curve ----------
def smooth_curve(xs, ys):
    xs = np.array(xs)
    ys = np.array(ys)
    if len(xs) < 3:
        return xs, ys
    interp = PchipInterpolator(xs, ys)
    xs_s = np.linspace(xs.min(), xs.max(), 300)
    ys_s = interp(xs_s)
    return xs_s, ys_s


# ---------- Plot function (2 graphs per experiment) ----------
def plot_experiment(json_path: str, output_prefix: str):
    data = load_experiment(json_path)

    param_name = data[0]["param_name"]
    xs = [entry["param_value"] for entry in data]

    win_mcts = [entry["winrate_vs_mcts"] for entry in data]
    win_rand = [entry["winrate_vs_random"] for entry in data]
    train_time = [entry["train_time_sec"] for entry in data]

    # Sort by parameter
    sorted_data = sorted(zip(xs, win_mcts, win_rand, train_time))
    xs, win_mcts, win_rand, train_time = map(list, zip(*sorted_data))

    # Smooth
    xs_s, mcts_s = smooth_curve(xs, win_mcts)
    _, rand_s = smooth_curve(xs, win_rand)
    _, time_s = smooth_curve(xs, train_time)

    # ------------------------------
    # GRAPH 1 — winrate metrics
    # ------------------------------
    plt.figure(figsize=(10, 6))
    plt.title(paramNameWinrateMap.get(param_name))

    plt.plot(xs_s, mcts_s, label="Винрейт против MCTS", linewidth=2)
    plt.plot(xs_s, rand_s, label="Винрейт против Random Agent", linewidth=2)

    plt.xlabel(paramNameMap.get(param_name))
    plt.ylabel("Винрейт")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_metrics.png")
    plt.close()

    # ------------------------------
    # GRAPH 2 — train time
    # ------------------------------
    plt.figure(figsize=(10, 6))
    plt.title(paramNameLearningTimeMap.get(param_name))

    plt.plot(xs_s, time_s, label="Время обучения", linewidth=2, color="green")

    plt.xlabel(paramNameMap.get(param_name))
    plt.ylabel("Время обучения в секундах")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_time.png")
    plt.close()

    print(f"Графики сохранены: {output_prefix}_metrics.png и {output_prefix}_time.png")


# ---------- Calls ----------
plot_experiment("experiment/mcts_train_simulations_result.json",
                "Количество симуляций MCTS")

plot_experiment("experiment/self_play_result.json",
                "Количество партий самообучения")

plot_experiment("experiment/learning_rate_result.json",
                "Параметр скорости обучения")

plot_experiment("experiment/epochs_result.json",
                "Количество эпох обучения")
