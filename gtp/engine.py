import queue
import subprocess
import threading
import time
from typing import Optional


class GTPClient:
    """Minimal GTP client over stdin/stdout. Thread-safe read loop."""

    def __init__(self, command: str, cwd: Optional[str] = None, env: Optional[dict] = None):
        self.proc = subprocess.Popen(
            command, shell=True, cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=1, universal_newlines=True
        )
        self._q = queue.Queue()
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()

    def _reader(self):
        for line in self.proc.stdout:
            self._q.put(line)

    def send(self, cmd: str, timeout: float = 5.0) -> str:
        if self.proc.poll() is not None:
            raise RuntimeError("Engine terminated")
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        # Read until blank line per GTP spec
        lines = []
        t0 = time.time()
        while True:
            try:
                line = self._q.get(timeout=timeout)
            except queue.Empty:
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"No response for: {cmd}")
                continue
            lines.append(line)
            if line.strip() == "":
                break
        return "".join(lines)

    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
