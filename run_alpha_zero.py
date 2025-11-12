import os
import time

from ai.alphazero.agent import AlphaZeroAgent
from ai.alphazero.train import AlphaZeroTrainer
from config import Config
from gtp.mohex import MoHexEngine
from hex_game import HexEnv
from utils.logging import get_logger
from utils.metrics import MetricsLogger
from utils.seed import set_seed


def evaluate(agent, size: int, games: int, time_per_move: float):
    wins = 0;
    losses = 0
    me = MoHexEngine(boardsize=size, time_per_move=time_per_move)
    try:
        for g in range(games):
            env = HexEnv(size)
            me.reset()
            agent_black = (g % 2 == 0)
            while not env.is_terminal():
                if env.current_player() == (0 if agent_black else 1):
                    a = agent.select_action(env, env.legal_actions())
                    r, c = env.action_to_rc(a)
                    env.apply_action(a)
                    me.play('b' if agent_black else 'w', me.rc_to_gtp(r, c))
                else:
                    color = 'w' if agent_black else 'b'
                    resp = me.genmove(color)
                    mv = resp.strip().split()[-1]
                    r, c = me.gtp_to_rc(mv)
                    env.apply_action(env.rc_to_action(r, c))
            w = env.winner()
            agent_won = (w == 0 and agent_black) or (w == 1 and not agent_black)
            wins += 1 if agent_won else 0
            losses += 0 if agent_won else 1
    finally:
        me.quit()
    winrate = wins / max(1, (wins + losses))
    return winrate


def main():
    log = get_logger("runner")
    set_seed(Config.SEED)
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    os.makedirs(Config.LOGS_DIR, exist_ok=True)

    trainer = AlphaZeroTrainer(
        size=Config.BOARD_SIZE,
        lr=Config.LEARNING_RATE,
        wd=Config.WEIGHT_DECAY
    )

    agent = AlphaZeroAgent(
        trainer.model,
        size=Config.BOARD_SIZE,
        sims=Config.SIMULATIONS,
        cpuct=Config.CPUCT
    )
    ml = MetricsLogger(Config.METRICS_CSV)
    t_start = time.time()
    best_winrate = 0.0

    for epoch in range(1, Config.TOTAL_EPOCHS + 1):
        # TODO: self-play → буфер → step(). Сейчас — заглушка: случайные данные
        import numpy as np

        s = np.zeros((Config.BATCH_SIZE, 3, Config.BOARD_SIZE, Config.BOARD_SIZE), dtype=np.float32)
        pi = np.zeros((Config.BATCH_SIZE, Config.BOARD_SIZE * Config.BOARD_SIZE), dtype=np.float32)
        v = np.zeros((Config.BATCH_SIZE,), dtype=np.float32)
        loss = trainer.step(s, pi, v)
        log.info(f"Epoch {epoch}/{Config.TOTAL_EPOCHS} loss={loss:.4f}")

    if epoch % Config.EVAL_EVERY_EPOCHS == 0:
        wr = evaluate(agent, Config.BOARD_SIZE, Config.GAMES_PER_EVAL, Config.TIME_PER_MOVE)
        best_winrate = max(best_winrate, wr)
        elapsed_h = (time.time() - t_start) / 3600.0
        # минимальный набор метрик на данном этапе
        ml.log(epoch=epoch, winrate=wr, time_to_best=elapsed_h)
        log.info(f"Eval@epoch {epoch}: winrate={wr:.3f} best={best_winrate:.3f}")

    # Завершение: контейнер можно оставить запущенным для последующих прогонов
    log.info("Done.")


if __name__ == '__main__':
    main()
