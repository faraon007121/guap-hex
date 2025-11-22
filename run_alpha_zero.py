import os
import time

from ai.alphazero.agent import AlphaZeroAgent
from ai.alphazero.mcts import MCTS, MCTSConfig
from ai.alphazero.network import PolicyValueNet
from ai.alphazero.train import AlphaZeroTrainer
from config import Config
from gtp.mohex import MoHexEngine, gtp_to_rc, rc_to_gtp
from hex.hex_board import OffsetHexBoard
from utils import docker
from utils.logging import get_logger
from utils.metrics import MetricsLogger
from utils.seed import set_seed


def evaluate(agent, size: int, games: int):
    wins = 0
    losses = 0
    me = MoHexEngine()
    for cmd in [
        "param_mohex num_threads 1",
        "param_mohex use_time_management 0",
        "param_mohex max_time 1",
        "param_mohex max_games 3000",
        "param_mohex max_memory 268435456",
        "param_mohex max_nodes 2000000",
        "param_mohex ponder 0",
    ]:
        me.execute_command(cmd)
    try:
        for g in range(games):
            env = OffsetHexBoard(size, size)
            me.set_board_size(size)
            agent_black = (g % 2 == 0)
            while not env.is_game_over:
                me.showboard()
                if env.current_player == (0 if agent_black else 1):
                    legal = env.legal_moves()
                    a = agent.select_action(env, legal)
                    r, c = env.action_to_rc(a)
                    env.apply_action(a)
                    me.play('b' if agent_black else 'w', rc_to_gtp(r, c))
                else:
                    color = 'w' if agent_black else 'b'
                    mv = me.genmove(color)
                    if mv.lower() in ("resign", "pass"):
                        wins += 1  # MoHex сдался → победа агента
                        break
                    r, c = gtp_to_rc(mv)
                    env.apply_action(env.rc_to_action(r, c))
            else:
                # партия закончилась по состоянию env
                w = env.winner()
                agent_won = (w == 0 and agent_black) or (w == 1 and not agent_black)
                if agent_won:
                    wins += 1
                else:
                    losses += 1
                continue  # к следующей игре

            # сюда попадём, если был break из-за resign
            # победа уже учтена, просто продолжаем цикл игр
            continue
    finally:
        me.quit()
    winrate = wins / max(1, (wins + losses))
    return winrate


def main():
    docker.boot_mohex_container()
    log = get_logger("runner")
    set_seed(Config.SEED)
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    os.makedirs(Config.LOGS_DIR, exist_ok=True)

    model = PolicyValueNet(board_size=Config.BOARD_WIDTH)
    mcts = MCTS(model, MCTSConfig())
    agent = AlphaZeroAgent(
        model,
        mcts
    )
    trainer = AlphaZeroTrainer(
        size=Config.BOARD_WIDTH,
        lr=Config.LEARNING_RATE,
        wd=Config.WEIGHT_DECAY
    )
    ml = MetricsLogger(Config.METRICS_CSV)
    t_start = time.time()
    best_winrate = 0.0

    for epoch in range(1, Config.TOTAL_EPOCHS + 1):
        # TODO: self-play → буфер → step(). Сейчас — заглушка: случайные данные
        import numpy as np

        s = np.zeros((Config.BATCH_SIZE, 3, Config.BOARD_WIDTH, Config.BOARD_HEIGHT), dtype=np.float32)
        pi = np.zeros((Config.BATCH_SIZE, Config.BOARD_WIDTH * Config.BOARD_HEIGHT), dtype=np.float32)
        v = np.zeros((Config.BATCH_SIZE,), dtype=np.float32)
        loss = trainer.step(s, pi, v)
        log.info(f"Epoch {epoch}/{Config.TOTAL_EPOCHS} loss={loss:.4f}")

        if epoch % Config.EVAL_EVERY_EPOCHS == 0:
            wr = evaluate(agent, Config.BOARD_WIDTH, Config.GAMES_PER_EVAL)
            best_winrate = max(best_winrate, wr)
            elapsed_h = (time.time() - t_start) / 3600.0
            # минимальный набор метрик на данном этапе
            ml.log(epoch=epoch, winrate=wr, time_to_best=elapsed_h)
            log.info(f"Eval@epoch {epoch}: winrate={wr:.3f} best={best_winrate:.3f}")

    log.info("Done.")


if __name__ == '__main__':
    main()
