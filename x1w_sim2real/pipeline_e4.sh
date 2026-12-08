#!/bin/bash
# E4 = pi05_base trained on sim + real at 50/50 per batch (co-training), same validation / stop rule as E2 and E3.
#   check -> train on 8 GPUs until the real validation plateaus -> physical-unit re-eval of the best checkpoint -> summary
# Log: logs/pipeline.log.   Start:  setsid nohup bash pipeline_e4.sh > /dev/null 2>&1 < /dev/null &
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
source $R/env.sh
L=$R/logs/pipeline.log
say() { echo "[$(date '+%F %T')] $*" >> $L; }
die() { say "FAILED: $*"; exit 1; }
cd $R/code
say "check e4_cotrain"; X1W_EXP=e4_cotrain JAX_PLATFORMS=cpu $PY run.py check >> $R/logs/check.log 2>&1 || die "check e4"
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>20000{f=1} END{exit !f}'; do
  say "waiting for GPUs (someone uses >20 GB)"; sleep 120; done
say "train e4_cotrain (8 GPUs)"
bash $R/train.sh e4_cotrain 0,1,2,3,4,5,6,7 || die "e4 training"
[ -f $R/results/e4_cotrain_best.json ] || die "e4 has no best checkpoint"
B=$(python3 -c "import json; print(json.load(open('$R/results/e4_cotrain_best.json'))['step'])")
CK=$(python3 -c "import json; print(json.load(open('$R/results/e4_cotrain_best.json'))['checkpoint'])")
say "physical-unit re-eval e4_cotrain@$B"
CUDA_VISIBLE_DEVICES=0 X1W_EXP=e4_cotrain X1W_FSDP=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 \
  $PY reeval.py e4_cotrain@$B $CK/params >> $R/logs/reeval_e4_cotrain.log 2>&1 || say "re-eval FAILED"
$PY summarize.py >> $R/logs/summary.log 2>&1 && say "summary written: results/summary.md" || say "summary FAILED"
say "e4 pipeline done"
