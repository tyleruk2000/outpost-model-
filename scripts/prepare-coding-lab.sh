#!/usr/bin/env bash
# Explicit installation action. Only the worker and package manifests enter the build.
set -eu
project_dir="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
endpoint=${DOCKER_HOST:-}
if [ -n "${DOCKER_CONTEXT:-}" ] || [ -z "$endpoint" ]; then
    endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
fi
case "$endpoint" in
    unix:///*) ;;
    *) echo "Select a local Docker context with a Unix socket before preparing the image." >&2; exit 1 ;;
esac
unset DOCKER_CONTEXT DOCKER_HOST BUILDX_BUILDER
exec docker --host "$endpoint" build --builder default --load --tag modellab-coding:1 "$project_dir/runtime/coding-laboratory"
