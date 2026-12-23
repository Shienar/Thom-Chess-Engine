from concurrent.futures import ThreadPoolExecutor
import re
import queue
from engine_wrapper import EngineProcess
from fen_loader import get_fen_list
import numpy as np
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


def test_fen(fen):
    global engine

    engine.send_command("ucinewgame\n")
    engine.set_fen(fen)
    engine.send_command(f"go depth {DEPTH}\n")

    output_lines = engine.read_until("bestmove")

    nodes_regex = re.compile(r"nodes\s*(\d+)")
    nodes = 0

    nodecount_info = nodes_regex.search(output_lines[-2])
    if nodecount_info:
        nodes = int(nodecount_info.group(1))

    return nodes

nodelist = np.zeros(len(fen_list))

for index, fen in enumerate(fen_list):
    print(f"\033[2K\r{index+1}/{len(fen_list)}", end = '')
    nodelist[index] = test_fen(fen.fen_string)

nodes = np.sum(nodelist)
avg = np.average(nodelist)
print(f"\033[2K\rTotal Nodes: {nodes:,}")
print(f"Average: {avg:,}")