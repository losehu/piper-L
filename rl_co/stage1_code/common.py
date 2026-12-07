"""Paths and constants shared by the sim->real comparison (X1W Piper-L arm, takeaway bag <-> rear basket)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('X1W_RUN_ROOT', '/data/nvme0/lingfang/x1w_sim2real_pi05_20261203'))
DATA = ROOT / 'dataset'
CAMS = ('head', 'lower', 'wrist')
ACTION_DIM = 7                       # link1..6 (rad), gripper width (m)
SIM_SRCS = {'rigid': Path('/home/lingfang/x1w_collect/data/x1w_bag_rigid_scenes_nonav'),
            'flex': Path('/home/lingfang/x1w_collect/data/x1w_bag_flex_scenes_nonav')}
SIM_GID_BASE = {'rigid': 0, 'flex': 10000}          # dataset episode id = base + LeRobot episode_index
REAL_ROOT = Path('/data/nvme0/lingfang/x1w_real_ft_20261203/dataset')   # prepared real data (396 eps, 60 val)
REAL_GID_BASE = 100000
PI05_BASE = '/data/nvme0/lingfang/home-cache/openpi/openpi-assets/checkpoints/pi05_base/params'
