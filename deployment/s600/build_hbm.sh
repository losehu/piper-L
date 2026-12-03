#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 PREPARED_DIRECTORY HOST_SDK PI05_CASE" >&2
    exit 2
fi
work=$(cd -- "$1" && pwd)
sdk=$(cd -- "$2" && pwd)
case_dir=$(cd -- "$3" && pwd)
cd "$work"
config="$work/case_performance.yml"
test -s "$config"
test -s model_002000/model.safetensors
test -f "$case_dir/host/calib_no_grad.py"
test -f "$sdk/llm_compression/scripts/compile.sh"
mkdir -p logs
exec 9>logs/performance.lock
flock -n 9
export PYTHONPATH="$sdk:$sdk/llm_compression/lightcompress${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
if ! test -f logs/performance-calibrated; then
    python -u "$case_dir/host/calib_no_grad.py" --config_path "$config" 2>&1 |
        tee logs/performance_calibration.log
    for part in visual lm action; do
        test -s "calib_performance/${part}_calibration.pth.tar"
    done
    touch logs/performance-calibrated
fi

# Only load pickle-based calibration outputs created above in this workspace.
if ! test -f logs/performance-compiled; then
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 bash "$sdk/llm_compression/scripts/compile.sh" --config_path "$config" 2>&1 |
        tee logs/performance_compile.log
    for part in _vision_ _language_ _action_; do
        find compile_performance -maxdepth 1 -name "*${part}*.hbm" -size +0c |
            awk 'END { exit NR != 1 }'
    done
    touch logs/performance-compiled
fi
