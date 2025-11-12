from typing import List, Tuple, Optional
import numpy as np


try:
    import pyspiel
except Exception as e:
    pyspiel = None


Color = int # 0=Black, 1=White


class HexEnv:
    def __init__(self, size: int = 13):
        if pyspiel is None:
            raise RuntimeError("OpenSpiel not available. pip install openspiel")
        self._game = pyspiel.load_game(f"hex({size})")
        self._state = self._game.new_initial_state()
        self.size = size


def reset(self):
    self._state = self._game.new_initial_state()


def current_player(self) -> Color:
    return self._state.current_player()


def legal_actions(self) -> List[int]:
    return self._state.legal_actions()


def apply_action(self, a: int):
    self._state.apply_action(a)


def is_terminal(self) -> bool:
    return self._state.is_terminal()


def winner(self) -> Optional[Color]:
    if not self.is_terminal():
        return None
    returns = self._state.returns()
    if returns[0] > 0: return 0
    if returns[1] > 0: return 1
    return None


def observation(self) -> np.ndarray:
    # TODO: Реализовать парсинг состояния в 3-плоскостное представление
    obs = np.zeros((3, self.size, self.size), dtype=np.float32)
    obs[2, :, :] = 1.0 if self.current_player() == 0 else 0.0
    return obs


def action_to_rc(self, action: int) -> Tuple[int,int]:
    r = action // self.size
    c = action % self.size
    return r, c


def rc_to_action(self, r: int, c: int) -> int:
    return r * self.size + c