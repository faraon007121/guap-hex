import subprocess
import threading
import queue
import time
from typing import Optional


class GTPExecClient:
    """
    GTP-клиент поверх `docker exec -i <container> <mohex_bin>`.
    Общается с движком через stdin/stdout, читает ответ до пустой строки.
    """

    def __init__(
        self,
        container_name: str = "mohex2",
        mohex_bin: str = "/usr/local/bin/MoHex2",
        start_timeout: float = 5.0,
        env: Optional[dict] = None,
    ):
        self.container_name = container_name
        self.mohex_bin = mohex_bin

        cmd = f"docker exec -i {self.container_name} {self.mohex_bin}"
        self.proc = subprocess.Popen(
            cmd,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,  # line-buffered
            env=env,
        )
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("Failed to open pipes for GTP engine process")

        # Фоновый поток чтения stdout -> очередь строк
        self._q: "queue.Queue[str]" = queue.Queue()
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

        # Опционально можно сделать быстрый handshake (например, list_commands),
        # но оставим только короткую задержку, чтобы процесс успел стартовать.
        t0 = time.time()
        while time.time() - t0 < start_timeout and self.proc.poll() is None and self._q.empty():
            time.sleep(0.01)

    def _reader_loop(self):
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        except Exception:
            # Процесс мог завершиться; очередь просто перестанет пополняться
            pass

    def send(self, cmd: str, timeout: float = 10.0) -> str:
        """
        Отправляет одну GTP-команду и читает ответ до пустой строки.
        Возвращает сырую строку ответа (включая префикс '=' или '?').
        Бросает TimeoutError при отсутствии ответа.
        """
        if self.proc.poll() is not None:
            raise RuntimeError("GTP engine process already terminated")

        # Отправляем команду
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

        # Собираем ответ до пустой строки
        chunks = []
        deadline = time.time() + timeout
        got_anything = False

        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"No response for: {cmd}")

            try:
                line = self._q.get(timeout=min(0.05, max(0.0, remaining)))
                got_anything = True
                chunks.append(line)
                # По спецификации GTP ответ заканчивается пустой строкой
                if line.strip() == "":
                    break
            except queue.Empty:
                # Если ничего не получили и процесс умер — выходим с ошибкой
                if self.proc.poll() is not None:
                    if not got_anything:
                        raise RuntimeError(f"GTP engine terminated before responding to: {cmd}")
                    break  # что успели собрать — вернём

        return "".join(chunks)

    def close(self):
        """
        Аккуратно завершает сессию GTP. Сначала пытается послать 'quit',
        затем завершает процесс, если он ещё жив.
        """
        try:
            if self.proc.poll() is None:
                try:
                    # Пытаемся корректно закрыть GTP
                    self.proc.stdin.write("quit\n")
                    self.proc.stdin.flush()
                except Exception:
                    pass
        finally:
            # Даём чуть времени завершиться естественно
            try:
                self.proc.wait(timeout=1.0)
            except Exception:
                pass
            # Если всё ещё жив — убиваем
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=1.0)
                except Exception:
                    pass
