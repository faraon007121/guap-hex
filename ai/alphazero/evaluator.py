import random
from typing import Tuple
from ..hex_game import HexEnv
from ..gtp.mohex import MoHexEngine, rc_to_gtp, gtp_to_rc


class VsMoHexEvaluator:
    def __init__(self, size: int, mohex_cmd: str, time_per_move: float = 1.0):
        self.size = size
        self.mohex_cmd = mohex_cmd
        self.time = time_per_move


def play_match(self, agent, games: int = 20, swap_rule: bool = True) -> Tuple[int,int]:
    wins = 0
    losses = 0
    mohex = MoHexEngine(self.mohex_cmd, boardsize=self.size, time_per_move=self.time)
    try:
        for g in range(games):
            env = HexEnv(self.size)
            mohex.reset()
            # Alternate colors
            agent_is_black = (g % 2 == 0)
            if agent_is_black:
                to_move = 0
            else:
                to_move = 0
            # Simple loop
            while not env.is_terminal():
                if env.current_player() == (0 if agent_is_black else 1):
                    # Our agent
                    legal = env.legal_actions()
                    a = agent.select_action(env, legal)
                    r, c = env.action_to_rc(a)
                    env.apply_action(a)
                    mohex.play("b" if agent_is_black else "w", rc_to_gtp(r,c))
                else:
                    # MoHex move
                    color = "w" if agent_is_black else "b"
                    resp = mohex.genmove(color)
                    # Parse =? B7 line; take last token
                    tokens = resp.strip().split()
                    mv = tokens[-1]
                    r, c = gtp_to_rc(mv)
                    env.apply_action(env.rc_to_action(r,c))
            w = env.winner()
            if (w == 0 and agent_is_black) or (w == 1 and not agent_is_black):
                wins += 1
            else:
                losses += 1
    finally:
        mohex.quit()
    return wins, losses