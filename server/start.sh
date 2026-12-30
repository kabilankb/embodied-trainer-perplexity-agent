#!/usr/bin/env bash
# Start the Embodied Perplexity Agent server (127.0.0.1:5581). Leave it running: it launches the
# training jobs as its own children. Uses the LeRobot environment in .venv (see the README).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TRAINER_AGENT_DIR="$(cd "$HERE/.." && pwd)"
exec python3 "$HERE/trainer_server.py"
