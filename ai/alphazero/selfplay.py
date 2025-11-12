import numpy as np
from typing import List, Tuple


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.s = []
        self.pi = []
        self.z = []
        self.capacity = capacity


def add_game(self, states: List[np.ndarray], policies: List[np.ndarray], result: int):
    for st, p in zip(states, policies):
        self.s.append(st)
        self.pi.append(p)
        self.z.append(result)
        # TODO: evict when > capacity


def sample(self, n: int):
    idx = np.random.choice(len(self.s), size=n, replace=False)
    return (
    np.stack([self.s[i] for i in idx]),
    np.stack([self.pi[i] for i in idx]),
    np.stack([self.z[i] for i in idx]),
    )