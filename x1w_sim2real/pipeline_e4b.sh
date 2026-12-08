#!/bin/bash
# E4b = pi05_base trained on sim + real pooled and sampled uniformly, i.e. at the natural frame ratio
# (sim 3,099,146 / real 227,334 = 93.2% / 6.8%) instead of E4's forced 50/50. Everything else (init, batch 128,
# peak LR 5e-5, warmup, shared norm stats, validation set) matches E4, so the ratio is the only difference.
# LR cosine-decays over the preset 20000 steps; the run stops earlier once both the real normalized action MAE and
# the real validation flow loss have plateaued.
#   check -> train on 8 GPUs -> physical-unit re-eval of the best checkpoint -> summary
# Log: logs/pipeline_e4b.log.  Start:  setsid nohup bash pipeline_e4b.sh > /dev/null 2>&1 < /dev/null &
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
source $R/env.sh
E=e4b_cotrain_prop
L=$R/logs/pipeline_e4b.log
say() { echo "[$(date '+%F %T')] $*" >> $L; }
die() { say "FAILED: $*"; exit 1; }
cd $R/code
say "check $E"; X1W_EXP=$E JAX_PLATFORMS=cpu $PY run.py check >> $R/logs/check.log 2>&1 || die "check $E"
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>20000{f=1} END{exit !f}'; do
  say "waiting for GPUs (someone uses >20 GB)"; sleep 120; done
say "train $E (8 GPUs)"
bash $R/train.sh $E 0,1,2,3,4,5,6,7 || die "$E training"
[ -f $R/results/${E}_best.json ] || die "$E has no best checkpoint"
B=$(python3 -c "import json; print(json.load(open('$R/results/${E}_best.json'))['step'])")
CK=$(python3 -c "import json; print(json.load(open('$R/results/${E}_best.json'))['checkpoint'])")
say "physical-unit re-eval $E@$B"
CUDA_VISIBLE_DEVICES=0 X1W_EXP=$E X1W_FSDP=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 \
  $PY reeval.py $E@$B $CK/params >> $R/logs/reeval_${E}.log 2>&1 || say "re-eval FAILED"
$PY summarize.py >> $R/logs/summary.log 2>&1 && say "summary written: results/summary.md" || say "summary FAILED"
say "e4b pipeline done"
