# hexai: AlphaZero-style Hex with MoHex2.0 baseline


Prereqs: Python 3.10+, PyTorch, OpenSpiel (pip), Docker (for MoHex2.0 inside container).


MoHex2.0: expose a command to run the engine (e.g., docker exec -i <container> /app/mohex). The GTP client pipes stdin/stdout.


Run quick sanity match:
python -m scripts.play_vs_mohex --boardsize 13 --mohex-cmd "docker exec -i mohex cgao3/mohex" --time-per-move 1.0