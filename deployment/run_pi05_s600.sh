#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD:$PWD/vendor/openpi/src:$PWD/vendor/openpi/packages/openpi-client/src:$PWD/vendor/pyAgxArm"
if [[ "${1:-}" == serve ]]; then
    shift
    exec .s600-venv/bin/python -m s600.serve "$@"
fi
exec .s600-venv/bin/python -m s600.run "$@"
