import numpy as np

from .mcts import MCTS, MCTSConfig


class AlphaZeroAgent:
    def __init__(self, model, size: int, sims: int = 800, cpuct: float = 1.5):
        self.size = size
        self.mcts = MCTS(model, MCTSConfig(cpuct=cpuct, sims=sims))
    def select_action(self, env, legal):
        pi, _ = self.mcts.search(env)
        legal_pi = [a for a in legal if pi[a] > 0]
        if not legal_pi:
            return int(legal[0])
        probs = [pi[a] for a in legal_pi]
        probs = np.array(probs, dtype=np.float32)
        probs /= probs.sum()
        choice = np.random.choice(len(legal_pi), p=probs)
        return int(legal_pi[choice])