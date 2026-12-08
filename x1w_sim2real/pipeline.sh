#!/bin/bash
# Whole sim->real comparison, unattended:
#   1) encode sim frames while the collection runs, wait for both collectors to finish cleanly
#   2) sim lowdim + split, merge with the real data, shared norm stats, pipeline checks
#   3) e1_sim_only on 8 GPUs until its sim validation plateaus
#   4) e2_sim_then_real (GPUs 0-3) and e3_real_only (GPUs 4-7) in parallel until their real validation plateaus
#   5) summary table + curves
# Log: logs/pipeline.log.   Start:  setsid nohup bash pipeline.sh > /dev/null 2>&1 < /dev/null &
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
source $R/env.sh
L=$R/logs/pipeline.log
say() { echo "[$(date '+%F %T')] $*" >> $L; }
die() { say "FAILED: $*"; exit 1; }
cd $R/code
C=/home/lingfang/x1w_collect/data
collecting() { for p in /proc/[0-9]*; do tr '\0' ' ' < $p/cmdline 2>/dev/null | grep -q "[c]ollect.py --out data/x1w_bag_.*_scenes_nonav" && return 0; done; return 1; }

e1_done() { [ -f $R/results/e1_sim_only_STOPPED.json ] || tail -1 $R/logs/e1_sim_only_supervisor.log 2>/dev/null | grep -q finished; }

if [ ! -f $R/logs/e1_sim_only_validation.jsonl ]; then        # data preparation (never redone once e1 started)
  say "encoding sim frames until the collection finishes"
  while pgrep -f "prepare_sim.py frames" >/dev/null; do sleep 60; done      # a watcher started by hand
  $PY prepare_sim.py frames --workers 40 --watch >> $R/logs/prepare_frames.log 2>&1 || die "frames"
  while collecting; do sleep 60; done
  for b in rigid flex; do
    grep -q "^dataset: data/x1w_bag_${b}_scenes_nonav  episodes=2000 " $C/x1w_bag_${b}_scenes_nonav.log || die "collection $b did not finish cleanly"
  done
  $PY prepare_sim.py frames --workers 96 >> $R/logs/prepare_frames.log 2>&1 || die "frames (final)"
  say "sim lowdim";  $PY prepare_sim.py lowdim >> $R/logs/prepare_lowdim.log 2>&1 || die "lowdim"
  say "merge";       $PY build.py >> $R/logs/build.log 2>&1 || die "build"
  say "norm stats";  X1W_EXP=e1_sim_only JAX_PLATFORMS=cpu $PY run.py stats >> $R/logs/stats.log 2>&1 || die "stats"
  for e in e1_sim_only e3_real_only; do
    say "check $e"; X1W_EXP=$e JAX_PLATFORMS=cpu $PY run.py check >> $R/logs/check.log 2>&1 || die "check $e"
  done
  while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>20000{f=1} END{exit !f}'; do
    say "waiting for GPUs (someone uses >20 GB)"; sleep 120; done
fi
if ! e1_done; then
  say "train e1_sim_only (8 GPUs)"
  bash $R/train.sh e1_sim_only 0,1,2,3,4,5,6,7 || die "e1 training"
  [ -f $R/results/e1_sim_only_best.json ] || die "e1 has no best checkpoint"
fi
say "check e2"; X1W_EXP=e2_sim_then_real JAX_PLATFORMS=cpu $PY run.py check >> $R/logs/check.log 2>&1 || die "check e2"
say "train e2_sim_then_real (GPUs 0-3) and e3_real_only (GPUs 4-7)"
bash $R/train.sh e2_sim_then_real 0,1,2,3 & P2=$!
bash $R/train.sh e3_real_only 4,5,6,7 & P3=$!
wait $P2; r2=$?; wait $P3; r3=$?
say "e2 exit $r2, e3 exit $r3"
$PY summarize.py >> $R/logs/summary.log 2>&1 && say "summary written: results/summary.md" || say "summary FAILED"
say "pipeline done"
