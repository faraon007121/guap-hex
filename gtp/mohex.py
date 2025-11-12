from utils.docker import CONTAINER_NAME, MOHEX_BIN
from .engine import GTPClient


class MoHexEngine:
    """Convenience wrapper for MoHex2.0 via GTP.
    Example command: "docker exec -i mohex cgao3/mohex --quiet"
    """

    def __init__(self, boardsize: int = 13, time_per_move: float = 1.0):
        command = f"docker exec -i {CONTAINER_NAME} {MOHEX_BIN}"
        self.cli = GTPClient(command)
        self.boardsize = boardsize
        self.time = time_per_move
        # Initialize
        self.send(f"boardsize {boardsize}")
        self.send("clear_board")
        self.send(f"time_settings 0 {int(max(1, self.time))} 1")  # basic GTP; engine-specific may ignore

    def send(self, cmd: str) -> str:
        resp = self.cli.send(cmd)
        return resp

    def play(self, color: str, move: str) -> str:
        return self.send(f"play {color} {move}")

    def genmove(self, color: str) -> str:
        # Some engines support "time_left"/"param_mohex time_per_move"; adapt if needed.
        return self.send(f"genmove {color}")

    def name(self) -> str:
        return self.send("name")

    def version(self) -> str:
        return self.send("version")

    def reset(self):
        self.send("clear_board")

    def quit(self):
        self.cli.close()

    # Helpers for Hex coords
    _COLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def rc_to_gtp(r: int, c: int) -> str:
        return f"{_COLS[c]}{r + 1}"

    def gtp_to_rc(s: str) -> tuple[int, int]:
        c = _COLS.index(s[0].upper())
        r = int(s[1:]) - 1
        return r, c
