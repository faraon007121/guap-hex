import atexit
import os
import subprocess


class DockerError(RuntimeError):
    pass


CONTAINER_NAME = "mohex2"
IMAGE_TAG = "mohex2:latest"
MOHEX_BIN = "/usr/local/bin/MoHex2"
BUILD_CONTEXT = os.path.join(os.path.dirname(__file__), "..", "mohex-docker")


def _boot_mohex_container() -> None:
    # 1. Проверяем наличие образа
    images = _run_sh_command("docker images --format '{{.Repository}}:{{.Tag}}'", check=False)
    if IMAGE_TAG not in images.splitlines():
        print(f"[Docker] Image {IMAGE_TAG} not found. Building...")
        _run_sh_command(f"docker build -t {IMAGE_TAG} {BUILD_CONTEXT}")
    else:
        print(f"[Docker] Image {IMAGE_TAG} already exists.")

    # 2. Проверяем наличие контейнера (в любом состоянии)
    containers = _run_sh_command("docker ps -a --format '{{.Names}}'", check=False)
    if CONTAINER_NAME in containers.splitlines():
        print(f"[Docker] Removing old container {CONTAINER_NAME}...")
        _run_sh_command(f"docker rm -f {CONTAINER_NAME}", check=False)

    # 3. Запускаем контейнер
    print(f"[Docker] Starting container {CONTAINER_NAME}...")
    _run_sh_command(f"docker run -d --name {CONTAINER_NAME} {IMAGE_TAG} --quiet")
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
_boot_mohex_container()
