import argparse
from hexai.azero.mcts import MCTS, MCTSConfig
from hexai.azero.network import PolicyValueNet
from hexai.hex_game import HexEnv
from hexai.azero.evaluator import VsMoHexEvaluator
import numpy as np


class RandomAgent:
    def __init__(self, size: int):
        self.size = size
    def select_action(self, env: HexEnv, legal):
        return int(np.random.choice(legal))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boardsize", type=int, default=13)
    ap.add_argument("--mohex-cmd", type=str, required=True)
    ap.add_argument("--time-per-move", type=float, default=1.0)
    ap.add_argument("--games", type=int, default=10)
    args = ap.parse_args()


    evaluator = VsMoHexEvaluator(args.boardsize, args.mohex_cmd, args.time_per_move)
    agent = RandomAgent(args.boardsize) # placeholder; replace with AlphaZero agent
    w, l = evaluator.play_match(agent, games=args.games)
    print(f"Wins: {w} Losses: {l} Winrate: {w/(w+l):.3f}")


if __name__ == "__main__":
    main()