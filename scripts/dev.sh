#!/usr/bin/env bash
# Start the lab for development: the API server on http://127.0.0.1:8321.
# (The web app joins this script once it exists.)
set -euo pipefail
cd "$(dirname "$0")/../server"
uv sync
exec uv run python -m modellab
