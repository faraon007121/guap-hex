import queue
import re
import subprocess
import threading
import time
from typing import Tuple

from config import Config
from constants.HexConstants import COLUMNS_STRING
from constants.HexConstants import WHITE_BLACK_MAP
from utils.docker import CONTAINER_NAME
from utils.docker import MOHEX_BIN
from utils.logging import get_logger


class GTPError(RuntimeError):
    pass


class _GTPClient:
    """
    Интерактивная GTP-сессия внутри контейнера через `docker exec -i`.
    - Один долгоживущий процесс.
    - Построчная буферизация stdout через `stdbuf -oL -eL`.
    - Синхронный обмен: send() читает до пустой строки (конец GTP-ответа).
    """

    def __init__(
            self
    ):
        cmd = ["docker", "exec", "-i", CONTAINER_NAME, MOHEX_BIN]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # построчная буферизация
        )

        self._q: "queue.Queue[str]" = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            # нормализуем переводы строк
            print(f"{re.sub(r'(\r?\n)$', '', line)}")
            self._q.put(line.replace("\r\n", "\n"))
        print("Breaking reading loop on mohex")
        self._q.put(None)  # EOF сигнал

    def send(self, cmd: str):
        if self._proc.poll() is not None:
            raise RuntimeError("Process already terminated")

        assert self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def read_lines_after_anchor(
            self,
            count: int,
            start_index: int = 0
    ) -> str:
        """
        Считывает `count` строк из вывода, начиная со строки после первой, содержащей "=".
        Если start_index > 0, пропускаем start_index строк после '=', затем читаем count строк.
        """
        lines = []
        anchor_found = False
        t0 = time.time()

        while True:
            remaining = Config.TIME_PER_MOVE - (time.time() - t0)
            if remaining <= 0:
                raise TimeoutError("Timeout waiting for output lines")

            try:
                line = self._q.get(timeout=remaining)
            except queue.Empty:
                continue

            if line is None:  # EOF
                break

            # нормализуем строку
            line = line.replace("\r", "").rstrip("\n")

            if not anchor_found:
                if line.startswith("?"):
                    raise GTPError("Invalid command provided")
                if line.startswith("="):
                    anchor_found = True
                    skipped = 0
                    if start_index == 0:
                        line = line[2:] if len(line) > 2 else ""
                        lines.append(line)
                    else:
                        skipped += 1
                continue

            # после знака "="
            if start_index > 0:
                skipped += 1
                if skipped < start_index:
                    continue

            lines.append(line)
            if len(lines) >= count:
                break

        return "".join(lines)

    def clear_out(self):
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def close(self):
        try:
            # Пытаемся корректно закрыться
            self.send("quit")
        except Exception:
            pass
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass


def rc_to_gtp(r: int, c: int) -> str:
    return f"{COLUMNS_STRING[c]}{r + 1}"


def gtp_to_rc(s: str) -> Tuple[int, int]:
    """
    Преобразует ход вида 'H9' в (row, col) 0-based.
    Бросает исключение на 'resign'/'pass' или неожиданных строках.
    """
    token = s.strip()
    if token in ("RESIGN", "PASS", ""):
        raise GTPError(f"Non-coordinate move returned: '{s}'")
    col_ch = token[0]
    if col_ch not in COLUMNS_STRING:
        raise GTPError(f"Unexpected move token: '{s}'")
    try:
        row = int(token[1:]) - 1
    except ValueError as e:
        raise GTPError(f"Cannot parse row in token '{s}'") from e
    col = COLUMNS_STRING.index(col_ch)
    return row, col


class MoHexEngine:

    def __init__(self):
        self._cli = _GTPClient()
        self._log = get_logger("Mohex-Engine")

    def name(self) -> str:
        self._cli.send("name")
        result = self._cli.read_lines_after_anchor(count=1)
        self._log.info(f"Name: {result}")
        return result

    def version(self) -> str:
        self._cli.send("version")
        result = self._cli.read_lines_after_anchor(count=1)
        self._log.info(f"Version: {result}")
        return result

    def set_board_size(self, n: int) -> None:
        self._cli.send(f"boardsize {n}")
        self._cli.read_lines_after_anchor(count=1)

    def clear_board(self) -> None:
        self._cli.send("clear_board")
        self._cli.read_lines_after_anchor(count=1)

    def showboard(self) -> str:
        self._log.info(f"Requesting board from mohex")
        self._cli.send("showboard")
        result = self._cli.read_lines_after_anchor(start_index=5, count=Config.BOARD_WIDTH)
        return result

    def play(self, color: str, move: str) -> None:
        """
        color: 'b'|'black' | 'w'|'white'
        move: 'H9' и т.п.
        """
        self._log.info(f"Playing {WHITE_BLACK_MAP.get(color)} on {move}")
        self._cli.send(f"play {color} {move}")
        self._cli.read_lines_after_anchor(count=1)

    def genmove(self, color: str) -> str:
        self._log.info(f"Generating move by {WHITE_BLACK_MAP.get(color)}")
        self._cli.send(f"genmove {color}")
        result = self._cli.read_lines_after_anchor(count=1)
        self._log.info(f"Generated move by {WHITE_BLACK_MAP.get(color)} on {result}")
        return result

    def quit(self):
        self._cli.close()

    def execute_command(self, command: str):
        self._log.info(f"Executing command: {command}")
        self._cli.send(command)
        self._cli.read_lines_after_anchor(count=1)
