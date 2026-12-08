#!/bin/bash
# Wait for the e4_cotrain_ckpts run to stop, then run the coverage-reliability error pass over every kept
# checkpoint (one per GPU, 8 at a time) and write the selection.  Log: logs/crb_driver.log
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
CK=/data/nvme1/lingfang/x1w_sim2real_pi05_20261203_checkpoints/pi05_x1w_s2r/e4_cotrain_ckpts
L=$R/logs/crb_driver.log
source $R/env.sh
echo "[$(date)] waiting for training to stop" >> $L
until [ -f $R/results/e4_cotrain_ckpts_STOPPED.json ]; do sleep 120; done
sleep 60                                            # let the last checkpoint finish writing
STEPS=$(ls $CK | grep -E '^[0-9]+$' | sort -n)
echo "[$(date)] checkpoints: $(echo $STEPS | tr '\n' ' ')" >> $L
cd $R/code
i=0
for s in $STEPS; do
  g=$((i % 8))
  [ -f $R/results/crb/err_$(printf %06d $s).npz ] && { echo "[$(date)] step $s already done" >> $L; i=$((i+1)); continue; }
  CUDA_VISIBLE_DEVICES=$g X1W_EXP=e4_cotrain_ckpts X1W_FSDP=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 \
    nohup $PY crb_select.py errors $s > $R/logs/crb_err_$s.log 2>&1 &
  i=$((i+1))
  [ $((i % 8)) -eq 0 ] && { echo "[$(date)] wave done at step $s" >> $L; wait; }
done
wait
echo "[$(date)] all error passes done" >> $L
X1W_EXP=e4_cotrain_ckpts JAX_PLATFORMS=cpu $PY crb_select.py select >> $L 2>&1
echo "[$(date)] selection written" >> $L
