"""Convert one x1w pi05 checkpoint from JAX/orbax to PyTorch (safetensors), for RL post-training in RLinf.

openpi's examples/convert_jax_model_to_pytorch.py only accepts a config name from openpi's own registry; our model
config lives in x1w_config, so this calls its convert_pi0_checkpoint directly with our Pi0Config.
The converter branches on `"pi05" in checkpoint_dir` -- our checkpoint path contains "pi05_x1w_s2r", so that holds.

usage: X1W_EXP=e4_cotrain_ckpts JAX_PLATFORMS=cpu python to_pytorch.py <step> <output dir> [precision]
"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import x1w_config

OPENPI = Path(os.environ.get('OPENPI_SRC', '/data/nvme0/lingfang/piper_grasp_20261111/openpi'))
spec = importlib.util.spec_from_file_location('conv', OPENPI / 'examples' / 'convert_jax_model_to_pytorch.py')
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

step, out = sys.argv[1], sys.argv[2]
precision = sys.argv[3] if len(sys.argv) > 3 else 'float32'
cfg = x1w_config.get_config()
ckpt = Path(cfg.checkpoint_dir) / str(step)          # the converter appends 'params' itself
assert (ckpt / 'params').exists(), ckpt
assert 'pi05' in str(ckpt), 'the converter detects pi05 from the path'
print(f'{ckpt} -> {out} ({precision}), action_horizon={cfg.model.action_horizon}, pi05={cfg.model.pi05}')
conv.convert_pi0_checkpoint(str(ckpt), precision, out, cfg.model)
# the converter looks for assets next to the checkpoint dir, which is not our layout: copy them here
src = ckpt / 'assets'
if src.exists():
    dst = Path(out) / 'assets'
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    print('assets:', sorted(p.name for p in dst.iterdir()))
