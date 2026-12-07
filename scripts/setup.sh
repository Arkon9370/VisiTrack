#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
if [ -n "${VISITRACK_PYTHON:-}" ]; then
    python_command="$VISITRACK_PYTHON"
else
    python_command=""
    for candidate in python3.12 python3.11 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            python_command="$candidate"
            break
        fi
    done
fi
if [ -z "$python_command" ] || ! "$python_command" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))'; then
    printf '%s\n' "Install Python 3.10–3.12 or set VISITRACK_PYTHON to its executable." >&2
    exit 1
fi
"$python_command" -m venv .venv
torch_index="${VISITRACK_TORCH_INDEX:-}"
if [ -z "$torch_index" ] && [ "$(uname -s)" = Linux ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        torch_index="https://download.pytorch.org/whl/cu121"
    else
        torch_index="https://download.pytorch.org/whl/cpu"
    fi
fi
if [ -n "$torch_index" ]; then
    .venv/bin/python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url "$torch_index"
fi
.venv/bin/python -m pip install -r requirements.txt -e .
