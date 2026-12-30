from concurrent.futures import ThreadPoolExecutor
import re
import os
import sys
import threading
import time

from engine_wrapper import EngineProcess
from fen_loader import get_fen_list

# Usage: py path/to/script [depth | 12] [fen_count | 64] [threads | 1]

ENGINE_PATH = "./target/Thom.exe"
DEPTH = 12
FEN_COUNT = 64
WORKERS = 1

if len(sys.argv) >= 2:
    DEPTH = max(1, int(sys.argv[1]))
if len(sys.argv) >= 3:
    FEN_COUNT = max(1, int(sys.argv[2]))
if len(sys.argv) >= 4:
    WORKERS = min(max(1, int(sys.argv[3])), os.cpu_count() or 1)


engine = EngineProcess(ENGINE_PATH)

file_dir = os.path.dirname(os.path.abspath(__file__))
fen_path = os.path.join(file_dir, 'middlegame.epd')
fen_list = get_fen_list(fen_path)[:FEN_COUNT]

thread_state = threading.local()
def init_thread_worker():
    thread_state.engine = EngineProcess(ENGINE_PATH)

NODES_REGEX = re.compile(r"nodes\s*(\d+)")
def test_fen(fen):
    engine = thread_state.engine

    engine.send_command("ucinewgame\n")
    engine.set_fen(fen)
    engine.send_command(f"go depth {DEPTH}\n")

    output_lines = engine.read_until("bestmove")
    match = NODES_REGEX.search(output_lines[-2])
    if match:
        return int(match.group(1))
    return 0


start_time = time.time_ns()
with ThreadPoolExecutor(max_workers=WORKERS, initializer=init_thread_worker) as pool:
    results = list(pool.map(test_fen, (fen.fen_string for fen in fen_list)))
end_time = time.time_ns()

total = sum(results)
avg = total / len(results)
print(f"\033[2K\rTotal Nodes: {total:,}")
print(f"Average: {avg:,}")
print(f"Time: {(end_time - start_time) / 1e9:,.4} seconds")