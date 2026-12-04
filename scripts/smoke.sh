#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
exec uv run --locked fluxrl train --config configs/smoke.yaml "$@"
