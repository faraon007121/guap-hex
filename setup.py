import os
import subprocess


def run(cmd):
    print(f"$ {cmd}")
    subprocess.check_call(cmd, shell=True)


print("[1] Создание venv...")
if not os.path.exists(".venv"):
    run("python3 -m venv .venv")

print("[2] Установка pip-зависимостей...")
run("pip install torch numpy tqdm docker psutil pandas")

print("[3] Сборка MoHex...")
run("docker build -t mohex2:latest ./mohex-docker")

print("✅ Done")
