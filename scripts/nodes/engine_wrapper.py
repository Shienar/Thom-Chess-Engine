import subprocess
import re
import numpy as np

fen_regex = re.compile(r"FEN:\s*(.*)")
class EngineProcess:
    def __init__(self, path):
        self.process = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1)

        self.send_command(f"uci\n")
        self.send_command(f"isready\n")

        output = self.read_until("readyok")
        spin_regex = re.compile(r"option name (?P<name>.+?) type spin default (?P<default>-?\d+) min (?P<min>-?\d+) max (?P<max>-?\d+)\.?")

        self.options: dict[str, int] = {}

        for line in output:
            match = spin_regex.match(line)
            if match is not None:
                self.options[match["name"]] = {
                    "default": int(match["default"]),
                    "min": int(match["min"]),
                    "max": int(match["max"]),
                }

    def send_command(self, cmd):
        self.process.stdin.write(cmd)
        self.process.stdin.flush()

    def read_until(self, keyword):
        output_lines = []
        while True:
            line = self.process.stdout.readline().rstrip("\n")
            if not line:
                break
            output_lines.append(line)
            if keyword in line:
                break
        return output_lines

    def update_values(self, option_names, values):
        for i, (name, value) in enumerate(zip(option_names, values)):
            self.process.stdin.write(f"setoption name {option_names[i]} value {values[i]}\n")
        self.process.stdin.flush()

    def set_fen(self, fen, move_list=None):
        cmd = f"position fen {fen}"
        if move_list is not None and len(move_list) > 0:
            cmd += " moves"
            for move in move_list:
                cmd += f" {move}"
        self.process.stdin.write(f"{cmd}\n")
        self.process.stdin.flush()
        return cmd

    def get_fen(self):
        self.send_command("print\n")
        output_lines = self.read_until("FEN")
        fen_info = fen_regex.search(output_lines[-1])
        if not fen_info:
            return "Invalid FEN"
        return fen_info.group(1)

    def close(self):
        try:
            self.send_command("quit\n")
            self.process.wait(1)
        except:
            self.process.kill()

    def __del__(self):
        self.close()