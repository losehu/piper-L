#!/bin/bash
# bf16 export of sim2real checkpoints in the arm deployment layout (piper-pi05-pipeline skill, section 5):
#   export/x1w_real_<step>/{params (bf16 orbax), assets/{shared_sim_real,pi05_x1w_real_train}/norm_stats.json,
#                           SHA256SUMS, export_verification.json}
#   export/x1w_real_<step>_run/dataset/episodes.json   -> arm weights/x1w_real_<step>/run/dataset/ (prompts, model info)
# The arm registers 7-D real models as checkpoints/x1w_real_<step> (id 100000+step) with asset_id pi05_x1w_real_train.
# These models were trained with the shared sim+real stats (shared_sim_real); the SAME file is also placed under
# pi05_x1w_real_train so the arm code loads the right stats unchanged. Never pair them with the old real-only stats.
#   bash export_s2r.sh e2_sim_then_real:6500 e3_real_only:5500 ...      (sequential, CPU-only, cores 160-191, nice)
R=/data/nvme0/lingfang/x1w_sim2real_pi05_20261203
CB=/data/nvme1/lingfang/x1w_sim2real_pi05_20261203_checkpoints/pi05_x1w_s2r
source $R/env.sh; mkdir -p $R/export $R/logs; cd $R/code
for spec in "$@"; do
  e=${spec%:*}; s=${spec#*:}; C=$CB/$e/$s; O=$R/export/x1w_real_$s; S=$R/export/.src_${e}_$s
  test -d $C/params || { echo "[$(date +%T)] no checkpoint $C"; continue; }
  test -e $O && { echo "[$(date +%T)] exists: $O (skipped)"; continue; }
  rm -rf $S; mkdir -p $S/assets/pi05_x1w_real_train && ln -s $C/params $S/params && cp -r $C/assets/shared_sim_real $S/assets/ \
    && cp $C/assets/shared_sim_real/norm_stats.json $S/assets/pi05_x1w_real_train/ || { echo "staging failed $e"; continue; }
  echo "[$(date +%T)] export $e@$s -> $O"
  taskset -c 160-191 nice -n 10 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 PYTHONPATH=$R/code \
    $PY export_bf16.py --source $S --output $O > $R/logs/export_${e}_$s.log 2>&1 || { echo "[$(date +%T)] FAILED $e (log logs/export_${e}_$s.log)"; continue; }
  mkdir -p ${O}_run/dataset
  $PY - "$R" "$e" "$s" "$C" > ${O}_run/dataset/episodes.json <<'PY'
import json, sys
R, e, s, C = sys.argv[1:]
m = json.load(open(f'{R}/dataset/episodes.json')); m.pop('episodes')
ph = {r['label']: r for r in map(json.loads, open(f'{R}/results/physical_eval.jsonl'))}.get(f'{e}@{s}', {})
m.update(step=int(s), model_id=100000 + int(s), experiment=e, source_checkpoint=C,
         norm_stats='shared_sim_real (real train frames + equal number of sim train frames); copied as pi05_x1w_real_train',
         val_physical={k: round(v, 3) for k, v in ph.items() if k.startswith(('real/', 'sim/')) and
                       k.endswith(('joint_mae_deg', 'joint_mae_deg_first10', 'gripper_mae_mm'))})
print(json.dumps(m, ensure_ascii=False, indent=1))
PY
  rm -rf $S
  echo "[$(date +%T)] done $e@$s: $(du -sh $O | cut -f1), $(wc -l < $O/SHA256SUMS) files in SHA256SUMS"
done
