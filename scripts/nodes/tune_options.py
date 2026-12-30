from concurrent.futures import ThreadPoolExecutor
import threading
import re
from engine_wrapper import EngineProcess
from fen_loader import get_fen_list
import os
import sys

# Usage: py path/to/script [depth | 12] [fen_count | 64] [threads | 1] [initial_offset | 1]

ENGINE_PATH = "./target/Thom.exe"
DEPTH = 12
FEN_COUNT = 64
WORKERS = 1
INITIAL_OFFSET = 1

if len(sys.argv) >= 2:
    DEPTH = max(1, int(sys.argv[1]))
if len(sys.argv) >= 3:
    FEN_COUNT = max(1, int(sys.argv[2]))
if len(sys.argv) >= 4:
    WORKERS = min(max(1, int(sys.argv[3])), os.cpu_count() or 1)
if len(sys.argv) >= 5:
    INITIAL_OFFSET = max(1, int(sys.argv[4]))

engine = EngineProcess(ENGINE_PATH)

file_dir = os.path.dirname(os.path.abspath(__file__))
fen_path = os.path.join(file_dir, 'middlegame.epd')
fen_list = get_fen_list(fen_path)[:FEN_COUNT]

print(f"Tuning {len(fen_list)} fens at depth {DEPTH} with {WORKERS} threads at K={INITIAL_OFFSET}")

options_list = [
    "history_bonus_scale",
    "history_bonus_offset",
    "history_penalty_scale",
    "history_penalty_offset",

    "capture_history_bonus_scale",
    "capture_history_bonus_offset",
    "capture_history_penalty_scale",
    "capture_history_penalty_offset",
]

values = [engine.options[name]["default"] for name in options_list]
best_values = values[:]

min_bounds = [engine.options[name]["min"] for name in options_list]
max_bounds = [engine.options[name]["max"] for name in options_list]

thread_state = threading.local()
def init_thread_worker():
    thread_state.engine = EngineProcess(ENGINE_PATH)

def dump_detailed_values(names, values, min_values, max_values):
    for name, value, min_value, max_value in zip(names, values, min_values, max_values):
        print(f"{name:<35} == {value:<7} in range [ {min_value:<7}, {max_value:>7} ]")
dump_detailed_values(options_list, best_values, min_bounds, max_bounds)

NODES_REGEX = re.compile(r"nodes (\d+)")
def test_fen(values, fen):
    engine = thread_state.engine

    engine.update_values(options_list, values)
    engine.send_command("ucinewgame\n")
    engine.set_fen(fen)
    engine.send_command(f"go depth {DEPTH}\n")

    output_lines = engine.read_until("bestmove")

    nodecount_info = NODES_REGEX.search(output_lines[-2])
    if nodecount_info:
        return int(nodecount_info.group(1))
    else:
        return 0

def evaluate_task(task):
    candidate_values, fen = task
    return test_fen(candidate_values, fen)

node_results: dict[frozenset[int], int] = {}
lowest_nodecount = 0
def get_node_count(values):
    global iteration, best_values, lowest_nodecount, k

    cached_result = node_results.get(frozenset(values))
    if cached_result is not None:
        return cached_result

    tasks = ( (values, fen.fen_string) for fen in fen_list )

    nodelist = list(pool.map(evaluate_task, tasks))
    node_count = sum(nodelist)

    node_results[frozenset(values)] = node_count

    return node_count

iteration = 0
lowest_nodecount = 0
k = INITIAL_OFFSET
with ThreadPoolExecutor(max_workers=WORKERS, initializer=init_thread_worker) as pool:
    lowest_nodecount = get_node_count(values)
    print(f"\033[1A\033[2KDefault values: {values} reached a nodecount of {lowest_nodecount:,}\n")

    # Texel tuning loop
    improving = True
    while improving:
        iteration += 1
        improving = False

        for i in range(len(values)):
            values = best_values[:]

            values[i] = min(best_values[i] + k, max_bounds[i])

            node_count = get_node_count(values)
            print(f"\033[1A\033[2K[iter = {iteration:>3}, k = {k:>3}]: Values {values} reached a nodecount of {node_count:,} | Best Values {best_values} reached a nodecount of {lowest_nodecount:,}")

            if node_count < lowest_nodecount:
                lowest_nodecount = node_count
                best_values = values[:]
                improving = True
            else:
                values[i] = max(best_values[i] - k, min_bounds[i])

                node_count = get_node_count(values)
                print(f"\033[1A\033[2K[iter = {iteration:>3}, k = {k:>3}]: Values {values} reached a nodecount of {node_count:,} | Best Values {best_values} reached a nodecount of {lowest_nodecount:,}")
                if node_count < lowest_nodecount:
                    lowest_nodecount = node_count
                    best_values = values[:]
                    improving = True

        print("\n", end='')

        if improving == False and k >= 2:
            k -= 1
            improving = True

dump_detailed_values(options_list, best_values, min_bounds, max_bounds)