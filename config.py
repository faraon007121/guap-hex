class Config:

    # --- Начальное зерно
    SEED = 42

    # --- Параметры доски ---
    BOARD_WIDTH = 13
    BOARD_HEIGHT = 13

    # --- Настройки времени ---
    TIME_PER_MOVE = 15.0  # секунды на ход

    # --- Настройки обучения ---
    TOTAL_EPOCHS = 5
    BATCH_SIZE = 256
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    SIMULATIONS = 800
    EVAL_EVERY_EPOCHS = 2
    GAMES_PER_EVAL = 40

    # --- Пути ---
    OUT_DIR = "./out"
    LOGS_DIR = "./out/logs"
    MODELS_DIR = "./out/models"
    METRICS_CSV = "./out/metrics.csv"

    # --- Параметры AlphaZero ---
    CPUCT = 1.5
    DIRICHLET_ALPHA = 0.3
    DIRICHLET_EPS = 0.25
