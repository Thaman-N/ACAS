#!/bin/bash
# Start cross-encoder reranker service on host.
# Usage: ./start-host.sh
# Override Python path: PYTHON=/path/to/python ./start-host.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-/home/thaman/proj8dec/packrank/myenv/bin/python}"

exec "$PYTHON" -m uvicorn app:app --host 0.0.0.0 --port 8001
