#!/bin/bash
# Supervisor for one experiment: auto-resume after a crash (max 5 restarts). Exit 0 when the run finished all steps
# or stopped early (validation.py writes results/<exp>_STOPPED.json and exits 0).
#   bash train.sh <exp> [gpu list, default 0-7]
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
EXP=$1; GPUS=${2:-0,1,2,3,4,5,6,7}
source $R/env.sh
export X1W_EXP=$EXP CUDA_VISIBLE_DEVICES=$GPUS XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.92}
export X1W_FSDP=$(echo $GPUS | tr ',' '\n' | wc -l)
mkdir -p $R/logs $R/results; cd $R/code
CK=$(JAX_PLATFORMS=cpu $PY -c "import x1w_config;print(x1w_config.get_config().checkpoint_dir)" 2>/dev/null | tail -1)
[ -n "$CK" ] || { echo "[$(date)] cannot resolve checkpoint dir" >> $R/logs/${EXP}_supervisor.log; exit 1; }
for attempt in 0 1 2 3 4 5; do
  [ -f $R/results/${EXP}_STOPPED.json ] && { echo "[$(date)] already stopped early" >> $R/logs/${EXP}_supervisor.log; exit 0; }
  if ls -d $CK/[0-9]* >/dev/null 2>&1; then ARGS=--resume; else rm -rf $CK; ARGS=; fi
  echo "[$(date)] attempt $attempt args=$ARGS gpus=$GPUS fsdp=$X1W_FSDP" >> $R/logs/${EXP}_supervisor.log
  $PY run.py train $ARGS >> $R/logs/${EXP}_train.log 2>&1; rc=$?
  [ $rc -eq 0 ] && { echo "[$(date)] finished" >> $R/logs/${EXP}_supervisor.log; exit 0; }
  echo "[$(date)] exit code $rc" >> $R/logs/${EXP}_supervisor.log; sleep 30
done
exit 1
