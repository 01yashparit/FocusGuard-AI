#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Virtual environment not found. Run scripts/install.command first."
    read -r -p "Press Enter to close..."
    exit 1
fi

.venv/bin/python main.py "$@"
EXIT_CODE=$?
if [ "${EXIT_CODE}" -ne 0 ]; then
    echo ""
    echo "FocusGuard AI exited with code ${EXIT_CODE}."
    read -r -p "Press Enter to close..."
    exit "${EXIT_CODE}"
fi
