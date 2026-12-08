#!/bin/bash
# Stop one experiment by PID (supervisor first so it does not relaunch). Checkpoints stay; resume with train.sh.
#   bash stop_training.sh <exp>
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203; EXP=$1
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null) || continue
  case "$c" in *"train.sh $EXP"*) kill ${p#/proc/} && echo "supervisor ${p#/proc/}";; esac
done
for p in /proc/[0-9]*; do
  [ "$(tr '\0' '\n' < $p/environ 2>/dev/null | grep -x "X1W_EXP=$EXP")" ] || continue
  c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$c" in *"run.py train"*) kill -INT ${p#/proc/} && echo "trainer ${p#/proc/}";; esac
done
echo "[$(date)] stopped by request" >> $R/logs/${EXP}_supervisor.log
