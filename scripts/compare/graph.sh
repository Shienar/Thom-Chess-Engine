#!/bin/bash

# bash graph.sh path/to/engine1.exe path/to/engine2.exe

COMPARE_SCRIPT_PATH="$(dirname "$0")/compare.sh"
GRAPH_SCRIPT_PATH="$(dirname "$0")/graph.py"

bash $COMPARE_SCRIPT_PATH $1 $2 | py $GRAPH_SCRIPT_PATH