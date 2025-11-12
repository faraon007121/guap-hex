from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class MCTSConfig:
    cpuct: float = 1.5
    sims: int = 800
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25


class Node:
    def __init__(self, prior: float, n_actions: int):
        self.prior = prior
        self.n = 0
        self.w = 0.0
        self.q = 0.0
        self.children: Dict[int, Node] = {}
        self.n_actions = n_actions


class MCTS:
    def __init__(self, model, cfg: MCTSConfig):
        self.model = model
        self.cfg = cfg


def search(self, env):
    # Placeholder: implement full PUCT with NN evaluation
    # Return uniform policy over legal moves as a safe default
    legal = env.legal_actions()
    pi = np.zeros(env.size * env.size, dtype=np.float32)
    for a in legal:
        pi[a] = 1.0 / max(1, len(legal))
    value = 0.0
    return pi, value