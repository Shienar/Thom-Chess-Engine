import re
from scipy.optimize import minimize
import numpy as np
from engine_wrapper import EngineProcess
from fen_loader import get_fen_list
import os
import sys

# Usage: py path/to/script [depth | 12] [fen_count | 64]

ENGINE_PATH = "./target/Thom.exe"
DEPTH = 12
FEN_COUNT = 64

if len(sys.argv) >= 2:
    DEPTH = max(1, int(sys.argv[1]))

if len(sys.argv) >= 3:
    FEN_COUNT = max(1, int(sys.argv[2]))

engine = EngineProcess(ENGINE_PATH)

file_dir = os.path.dirname(os.path.abspath(__file__))
fen_path = os.path.join(file_dir, 'middlegame.epd')
fen_list = get_fen_list(fen_path)[:FEN_COUNT]

print(f"Tuning {len(fen_list)} fens at depth {DEPTH}")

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

values = np.array([engine.options[name]["default"] for name in options_list], dtype=np.float32)
best_values = np.copy(values)

# Faster to do smaller search around local minimum.
min_bounds = np.array([engine.options[name]["min"] for name in options_list], dtype=np.float32)
max_bounds = np.array([engine.options[name]["max"] for name in options_list], dtype=np.float32)
bounds = [(min, max) for min, max in zip(min_bounds, max_bounds)]

def dump_detailed_values(names, values, min_values, max_values):
    for name, value, min_value, max_value in zip(names, values, min_values, max_values):
        print(f"{name:<35} == {value:<7} in range [ {min_value:<7}, {max_value:>7} ]")
dump_detailed_values(options_list, best_values, min_bounds, max_bounds)


def test_fen(values, fen):
    global engine

    engine.update_values(options_list, values)
    engine.send_command("ucinewgame\n")
    engine.set_fen(fen)
    engine.send_command(f"go depth {DEPTH}\n")

    output_lines = engine.read_until("bestmove")

    nodes_regex = re.compile(r"nodes (\d+)")
    nodes = 0

    nodecount_info = nodes_regex.search(output_lines[-2])
    if nodecount_info:
        nodes = int(nodecount_info.group(1))
    return nodes

lowest_nodecount = 0
def get_node_count(values, func):
    global iteration
    global best_values
    global lowest_nodecount

    rounded_values = [round(p) for p in values]

    nodelist = np.zeros(len(fen_list))
    for index, fen in enumerate(fen_list):
        nodelist[index] = func(rounded_values, fen.fen_string)
    nodes = np.sum(nodelist)

    if lowest_nodecount != 0:
        print(f"\033[1A\033[2K[{iteration}]: Values {rounded_values} reached a nodecount of {nodes:,} | Best Values {best_values} reached a nodecount of {lowest_nodecount:,}")

    if nodes < lowest_nodecount:
        best_values = rounded_values[:]
        lowest_nodecount = nodes

    return nodes

iteration = 0
lowest_nodecount = get_node_count(best_values, test_fen)
rng = np.random.default_rng()
print(f"Default values: {values} reached a nodecount of {lowest_nodecount:,}\n")
while True:
    iteration = iteration + 1
    pre_nodecount = lowest_nodecount
    result = minimize(
        get_node_count,
        values,
        args=test_fen,
        method='Powell',
        bounds=bounds,
        options={
            'xtol': 1.0,
            'ftol': 1.0,
            'disp': False
        }
    )
    rounded_values = np.array([round(p) for p in result.x])
    if pre_nodecount <= lowest_nodecount:
        break

    values = best_values[:]
dump_detailed_values(options_list, best_values, min_bounds, max_bounds)