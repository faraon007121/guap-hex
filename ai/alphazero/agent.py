from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class AlphaZeroAgent:
    """
    Связка нейросети и MCTS. Возвращает ход по распределению pi из поиска.
    Ожидается, что self.mcts.search(env) -> (pi, value), где
    pi — вектор длины size*size с вероятностями по всем действиям.
    """

    def __init__(
            self,
            model,  # PyTorch-модель policy+value (не используется напрямую здесь)
            mcts,  # Экземпляр MCTS, имеющий метод search(env) -> (pi, value)
            temperature: float = 0.0,  # Температура выбора хода (0.0 = argmax)
            epsilon_random: float = 0.0,  # Вероятность полностью случайного хода (например, для self-play)
    ):
        self.model = model
        self.mcts = mcts
        self.temperature = float(temperature)
        self.epsilon_random = float(epsilon_random)

    def select_action(
            self,
            env,
            legal_actions: Optional[Sequence[int]] = None,
            temperature: Optional[float] = None,
    ) -> int:
        """
        Выбрать одно действие в текущем состоянии env.
        env: объект доски (например, HexBoard) с методами legal_actions(), size, и т.д.
        legal_actions: опционально список допустимых действий; если None — берём из env.
        temperature: перекрывает self.temperature на один вызов.
        """
        if legal_actions is None:
            legal_actions = env.legal_actions()
        legal = np.array(legal_actions, dtype=np.int64)

        # Случайная разведка с вероятностью epsilon_random
        if self.epsilon_random > 0.0 and np.random.rand() < self.epsilon_random:
            return int(np.random.choice(legal))

        # Запуск MCTS-поиска
        pi_all, _ = self.mcts.search(env)  # pi по всем действиям длиной size*size
        pi_all = np.asarray(pi_all, dtype=np.float32)

        # Маскирование на легальные ходы
        if pi_all.ndim != 1 or pi_all.shape[0] != env.size * env.size:
            raise ValueError("MCTS.search(env) must return pi of shape [size*size].")
        pi_masked = np.zeros_like(pi_all, dtype=np.float32)
        if len(legal) > 0:
            pi_masked[legal] = pi_all[legal]
        s = float(pi_masked.sum())

        # Если MCTS вернул нули (например, заглушка) — берём равномерно по легальным
        if s <= 0.0:
            pi_masked[:] = 0.0
            if len(legal) == 0:
                raise RuntimeError("No legal actions available.")
            pi_masked[legal] = 1.0 / len(legal)
        else:
            pi_masked /= s

        # Применение температуры
        T = self.temperature if temperature is None else float(temperature)
        if T > 1e-8:
            # степенное преобразование вероятностей
            with np.errstate(divide="ignore", invalid="ignore"):
                pi_temp = np.power(pi_masked, 1.0 / T, where=(pi_masked > 0))
            z = pi_temp.sum()
            if z > 0:
                pi_sample = pi_temp / z
            else:
                # деградация в равномерное по легальным, если что-то пошло не так
                pi_sample = np.zeros_like(pi_masked)
                pi_sample[legal] = 1.0 / len(legal)
            action = int(np.random.choice(pi_sample.shape[0], p=pi_sample))
        else:
            # детерминированный выбор argmax
            action = int(np.argmax(pi_masked))

        # Гарантируем, что выбранный ход легален
        if action not in legal:
            # если из-за численной ошибки выбрали не легальный — откатываемся на случайный легальный
            action = int(np.random.choice(legal))
        return action

    def policy(
            self,
            env,
            legal_actions: Optional[Sequence[int]] = None,
            normalize: bool = True,
    ) -> np.ndarray:
        """
        Вернуть распределение pi по всем действиям (маскированное по легальным).
        Удобно для логирования, обучения (target policy) и отладки.
        """
        if legal_actions is None:
            legal_actions = env.legal_actions()
        legal = np.array(legal_actions, dtype=np.int64)

        pi_all, _ = self.mcts.search(env)
        pi_all = np.asarray(pi_all, dtype=np.float32)

        pi = np.zeros_like(pi_all, dtype=np.float32)
        if len(legal) > 0:
            pi[legal] = pi_all[legal]
        if normalize:
            s = float(pi.sum())
            if s > 0:
                pi /= s
            else:
                pi[:] = 0.0
                pi[legal] = 1.0 / len(legal)
        return pi
