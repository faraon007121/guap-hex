# Используем Ubuntu 22.04
FROM ubuntu:22.04

# Устанавливаем зависимости
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libboost-all-dev \
    libdb-dev \
    python3 \
    python3-pip \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Клонируем репозиторий benzene‑vanilla‑cmake
WORKDIR /opt
RUN git clone https://github.com/cgao3/benzene-vanilla-cmake.git MoHex2.0

# Переходим в директорию сборки
WORKDIR /opt/MoHex2.0
RUN mkdir build
WORKDIR /opt/MoHex2.0/build

# Собираем MoHex2.0
RUN cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)

# Добавляем бинарник в PATH (имя бинаря: mohex)
RUN ln -s /opt/MoHex2.0/build/src/mohex/mohex /usr/local/bin/MoHex2

# Точка входа: запускаем движок
ENTRYPOINT ["MoHex2"]