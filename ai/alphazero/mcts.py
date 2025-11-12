import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch


@dataclass
class MCTSConfig:
    sims: int = 800
    cpuct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    device: str = "cpu"


class _Node:
    __slots__ = ("P", "N", "W", "Q", "children", "is_expanded")

    def __init__(self, prior: float):
        self.P = float(prior)  # априорная вероятность (policy)
        self.N = 0  # число посещений
        self.W = 0.0  # суммарная ценность
        self.Q = 0.0  # средняя ценность
        self.children: Dict[int, _Node] = {}
        self.is_expanded = False


class MCTS:
    """
    Реализация PUCT-поиска:
      - при расширении узла — запрос к PolicyValueNet;
      - маскирование нелегальных ходов и нормализация policy;
      - обратное распространение ценности с инверсией знака при смене игрока.
    Ожидается интерфейс доски (HexBoard):
      - legal_actions() -> List[int]
      - apply_action(a: int)
      - is_terminal() -> bool
      - winner() -> Optional[int]  # 0/1
      - current_player() -> int    # 0/1
      - rc_to_action / action_to_rc (необязательно для MCTS)
    """

    def __init__(self, model, cfg: MCTSConfig):
        self.model = model
        self.cfg = cfg
        self.root: Optional[_Node] = None
        self.root_env_snapshot = None  # копия состояния корня
        self.N2 = model.N * model.N

    def _nn_eval(self, env) -> Tuple[np.ndarray, float]:
        """
        Преобразует состояние env в тензор и запускает модель.
        Возвращает: policy (np.ndarray shape [N*N]), value (float in [-1,1])
        """
        # Кодировка: 3 плоскости (чёрные, белые, кто ходит)
        N = self.model.N
        s = np.zeros((1, 3, N, N), dtype=np.float32)
        # Быстрая инкрементальная кодировка из env.board ([-1,0,1])
        for a, v in enumerate(env.board):
            r, c = divmod(a, N)
            if v == 0:
                s[0, 0, r, c] = 1.0
            elif v == 1:
                s[0, 1, r, c] = 1.0
        s[0, 2, :, :] = 1.0 if env.current_player() == 0 else 0.0

        with torch.no_grad():
            x = torch.from_numpy(s).to(self.cfg.device)
            p_logits, v = self.model(x)
            p = torch.softmax(p_logits, dim=1).cpu().numpy()[0]
            value = float(v.cpu().numpy()[0, 0])
        return p, value

    def _expand(self, node: _Node, env) -> float:
        """
        Расширяет узел: вызывает сеть, маскирует нелегальные ходы, нормализует policy.
        Возвращает оценку value текущей позиции.
        """
        policy, value = self._nn_eval(env)
        legal = env.legal_actions()
        mask = np.zeros_like(policy, dtype=np.float32)
        if len(legal) == 0:
            # Патологический случай: нет ходов — терминал
            node.is_expanded = True
            return value
        mask[legal] = 1.0
        policy = policy * mask
        s = policy.sum()
        if s <= 1e-12:
            policy[legal] = 1.0 / len(legal)
        else:
            policy /= s

        # Инициализируем детей
        for a in legal:
            node.children[a] = _Node(float(policy[a]))
        node.is_expanded = True
        return value

    def _puct_select(self, node: _Node) -> int:
        """
        Выбор действия по формуле PUCT.
        """
        # Добавим «root noise» только в корне и только один раз — в search()
        sqrt_sum = math.sqrt(max(1, node.N))
        best_score = -1e18
        best_action = -1
        for a, ch in node.children.items():
            U = self.cfg.cpuct * ch.P * (sqrt_sum / (1 + ch.N))
            score = ch.Q + U
            if score > best_score:
                best_score = score
                best_action = a
        return best_action

    def _simulate(self, env, node: _Node, to_play: int) -> float:
        """
        Одна симуляция:
          - спускаемся по дереву с PUCT-выбором,
          - при первом «листе» расширяем NN,
          - бэкапим value (с инвертированием при смене игрока).
        Возвращает value относительно игрока to_play.
        """
        # Терминал?
        if env.is_terminal():
            w = env.winner()
            if w is None:
                return 0.0
            return 1.0 if w == to_play else -1.0

        # Если узел ещё не расширен — расширяем
        if not node.is_expanded:
            v = self._expand(node, env)
            # value сети дан относительно текущего игрока env.current_player()
            cur = env.current_player()
            return v if cur == to_play else -v

        # Выбор действия по PUCT
        a = self._puct_select(node)
        child = node.children[a]

        # Спускаемся: скопируем env (нужна изоляция симуляции)
        next_env = copy.deepcopy(env)
        next_env.apply_action(a)

        # Рекурсия
        v = self._simulate(next_env, child, to_play)

        # Бэкап
        child.N += 1
        child.W += v
        child.Q = child.W / child.N

        node.N += 1
        return v

    def _add_dirichlet_noise(self, node: _Node, alpha: float, eps: float):
        if not node.children:
            return
        actions = list(node.children.keys())
        priors = np.array([node.children[a].P for a in actions], dtype=np.float32)
        noise = np.random.dirichlet([alpha] * len(actions)).astype(np.float32)
        mixed = (1 - eps) * priors + eps * noise
        for a, p in zip(actions, mixed):
            node.children[a].P = float(p)

    def search(self, root_env) -> Tuple[np.ndarray, float]:
        """
        Запускает cfg.sims симуляций из текущего состояния.
        Возвращает:
          - policy_pi: распределение по всем действиям [N*N] ∝ N(s,a),
          - root_value: оценка корня (средняя Q).
        """
        # Корневой узел
        self.root_env_snapshot = copy.deepcopy(root_env)
        self.root = _Node(prior=1.0)

        # Первичное расширение + корневой noise
        _ = self._expand(self.root, self.root_env_snapshot)
        self._add_dirichlet_noise(self.root, self.cfg.dirichlet_alpha, self.cfg.dirichlet_eps)

        # Симуляции
        to_play = root_env.current_player()
        for _ in range(self.cfg.sims):
            env_copy = copy.deepcopy(self.root_env_snapshot)
            self._simulate(env_copy, self.root, to_play)

        # Политика из посещений
        pi = np.zeros(self.N2, dtype=np.float32)
        for a, ch in self.root.children.items():
            pi[a] = ch.N
        if pi.sum() > 0:
            pi /= pi.sum()

        # Оценка корня: средняя по детям (взвешенная посещениями)
        totalN = sum(ch.N for ch in self.root.children.values()) or 1
        root_value = sum((ch.Q * ch.N) for ch in self.root.children.values()) / totalN
        return pi, float(root_value)
