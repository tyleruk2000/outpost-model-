#!/usr/bin/env bash
set -eu
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir/server"
exec uv run --locked --offline python -m modellab.coding_laboratory.helper
