import atexit
import os
import subprocess
import time


class DockerError(RuntimeError):
    pass


CONTAINER_NAME = "mohex2"
IMAGE_TAG = "mohex2:latest"
MOHEX_BIN = "/usr/local/bin/MoHex2"
CONTAINER_PORT = 8080
BUILD_CONTEXT = os.path.join(os.path.dirname(__file__), "..", "mohex-docker")


def boot_mohex_container() -> None:
    # 1) Проверяем образ (через inspect надёжнее, чем парсить список)
    img_check = subprocess.run(
        f"docker image inspect {IMAGE_TAG} >NUL 2>&1" if os.name == "nt" else f"docker image inspect {IMAGE_TAG} >/dev/null 2>&1",
        shell=True
    )
    if img_check.returncode != 0:
        print(f"[Docker] Image {IMAGE_TAG} not found. Building...")
        _run_sh_command(f"docker build -t {IMAGE_TAG} {BUILD_CONTEXT}")
    else:
        print(f"[Docker] Image {IMAGE_TAG} already exists.")

    # 2) Ищем контейнер по точному имени и читаем статус
    out = _run_sh_command("docker ps -a --filter \"name=^/mohex2$\" --format \"{{.ID}} {{.Status}}\"",
                          check=False).strip()
    if out:
        cid, *status_parts = out.split()
        status = " ".join(status_parts)  # e.g. "Up 2 hours" или "Exited (0) ..."
        if status.lower().startswith("up"):
            print(f"[Docker] Container {CONTAINER_NAME} already running.")
            return
        # контейнер существует, но не запущен — пробуем стартовать
        print(f"[Docker] Starting existing container {CONTAINER_NAME}...")
        start_res = subprocess.run(f"docker start {CONTAINER_NAME}", shell=True)
        if start_res.returncode == 0:
            print(f"[Docker] Container {CONTAINER_NAME} started.")
            return
        # старт не удался — удаляем по ID и ждём освобождения имени
        print(f"[Docker] Removing broken container {CONTAINER_NAME} (id={cid})...")
        _run_sh_command(f"docker rm -f {cid}", check=False)
        for _ in range(20):
            chk = _run_sh_command("docker ps -a --filter \"name=^/mohex2$\" --format \"{{.ID}}\"", check=False).strip()
            if not chk:
                break
            time.sleep(0.25)
        else:
            raise DockerError(f"Container name '{CONTAINER_NAME}' is still reserved after removal.")
    # 3) Контейнера нет — создаём новый и запускаем в фоне
    print(f"[Docker] Creating container {CONTAINER_NAME}...")
    _run_sh_command(f"docker run -d --name {CONTAINER_NAME} {IMAGE_TAG}")
    print(f"[Docker] Container {CONTAINER_NAME} is ready.")


def _run_sh_command(cmd: str, check: bool = True) -> str:
    """Выполняет shell-команду и возвращает stdout, при ошибке — бросает DockerError."""
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise DockerError(
            f"Command failed: {cmd}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _cleanup_container():
    """Удаляет контейнер при завершении программы."""
    try:
        _run_sh_command(f"docker rm -f {CONTAINER_NAME}", check=False)
        print(f"[Docker] Container {CONTAINER_NAME} removed on exit.")
    except Exception as e:
        print(f"[Docker] Cleanup failed: {e}")


atexit.register(_cleanup_container)
