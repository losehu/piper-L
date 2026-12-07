"""pi05 configs for the sim->real comparison on the X1W Piper-L arm (takeaway bag into / out of the rear basket).

Experiments ($X1W_EXP, defined in EXPERIMENTS.json):
  e1_sim_only       pi05_base -> sim data (12 scenes, rigid + flex bag, no-nav)
  e2_sim_then_real  best e1 checkpoint -> real teleop data
  e3_real_only      pi05_base -> real teleop data (same recipe as e2)
Shared by all three: 7-d state/action, prompts, camera mapping, normalization stats (real train frames + the same number
of randomly drawn sim train frames), and the validation set (sim val + real val, scored separately and combined).

Camera mapping (pi05 slot <- camera), images already upright and 224x224 in the prepared data:
  base_0_rgb <- head (sim head rot90 k=1 | real cam2 rot90 k=-1), left_wrist_0_rgb <- wrist (sim wrist | real cam0),
  right_wrist_0_rgb <- lower (sim lower | real cam1 top_left).
Actions 0-5 are trained as deltas w.r.t. the current joint state; the gripper target stays absolute.
"""
import dataclasses, json, os
import numpy as np
from openpi import transforms
from openpi.models import pi0_config
from openpi.policies.libero_policy import _parse_image
from openpi.training import config, optimizer, weight_loaders

from common import ROOT, ACTION_DIM, PI05_BASE

NAME = os.environ.get('X1W_NAME', 'pi05_x1w_s2r')
DELTA_MASK = transforms.make_bool_mask(6, -(ACTION_DIM - 6))
NORM_ID = 'shared_sim_real'


def experiment():
    return os.environ['X1W_EXP']


def plan(exp=None):
    e = json.loads((ROOT / 'EXPERIMENTS.json').read_text())
    return {**e['common'], **e[exp or experiment()], 'exp_name': exp or experiment()}


def init_params(p):
    if p['init'] == 'pi05_base':
        return PI05_BASE
    if p['init'].startswith('best:'):
        b = json.loads((ROOT / 'results' / f"{p['init'][5:]}_best.json").read_text())
        return b['checkpoint'] + '/params'
    return p['init']


@dataclasses.dataclass(frozen=True)
class X1wInputs(transforms.DataTransformFn):
    def __call__(self, data):
        if not bool(data.get('head_is_upright', False)):
            raise ValueError('head image must already be upright')
        head = _parse_image(data['head']); lower = _parse_image(data['lower']); wrist = _parse_image(data['wrist'])
        state = np.asarray(data['state'], dtype=np.float32)
        if state.shape != (ACTION_DIM,):
            raise ValueError(f'state shape {state.shape}')
        out = {'state': state,
               'image': {'base_0_rgb': head, 'left_wrist_0_rgb': wrist, 'right_wrist_0_rgb': lower},
               'image_mask': {'base_0_rgb': np.True_, 'left_wrist_0_rgb': np.True_, 'right_wrist_0_rgb': np.True_},
               'prompt': data['prompt']}
        if 'actions' in data:
            out['actions'] = np.array(data['actions'], dtype=np.float32, copy=True)
        return out


@dataclasses.dataclass(frozen=True)
class X1wOutputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {'actions': np.asarray(data['actions'])[..., :ACTION_DIM]}


@dataclasses.dataclass(frozen=True)
class X1wDataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        group = transforms.Group(inputs=[X1wInputs(), transforms.DeltaActions(DELTA_MASK)],
                                 outputs=[transforms.AbsoluteActions(DELTA_MASK), X1wOutputs()])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), data_transforms=group,
                                   model_transforms=config.ModelTransformFactory()(model_config),
                                   action_sequence_keys=('action',))


def get_config(split=None, exp=None, **overrides):
    p = plan(exp); split = split or p['train']
    meta = json.loads((ROOT / 'dataset/episodes.json').read_text())
    init = init_params(p) if p['init'] == 'pi05_base' or (ROOT / 'results' / f"{p['init'][5:]}_best.json").exists() else 'pending'
    cfg = config.TrainConfig(
        name=NAME, project_name=NAME, exp_name=p['exp_name'],
        model=pi0_config.Pi0Config(pi05=True, action_horizon=p['action_horizon']),
        data=X1wDataConfig(repo_id='local/x1w_' + split,
                           assets=config.AssetsConfig(assets_dir=str(ROOT / 'assets' / NAME), asset_id=NORM_ID),
                           base_config=config.DataConfig(prompt_from_task=False)),
        weight_loader=weight_loaders.CheckpointWeightLoader(init),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=p['warmup_steps'], peak_lr=p['peak_lr'],
                                                  decay_steps=p['steps'], decay_lr=p['peak_lr'] * 0.1),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0), ema_decay=p['ema'],
        batch_size=p['batch_size'], num_workers=p['num_workers'], num_train_steps=p['steps'],
        log_interval=50, save_interval=p['save_interval'], keep_period=p['save_interval'],   # pruning: validation.py
        assets_base_dir=str(ROOT / 'assets'), checkpoint_base_dir=p['checkpoint_base_dir'],
        wandb_enabled=False, fsdp_devices=int(os.environ.get('X1W_FSDP', '8')),
        policy_metadata={'robot': 'x1w_piper_l_arm', 'experiment': p['exp_name'], 'train_split': p['train'],
                         'init_checkpoint': init, 'fps': 30, 'action_horizon': p['action_horizon'],
                         'action_dim': ACTION_DIM, 'state_names': meta['state_names'],
                         'action_names': meta['action_names'], 'prompts': meta['prompts'],
                         'camera_mapping': {'base_0_rgb': 'head: sim head rot90 k=1 | real cam2 rot90 k=-1 (upright)',
                                            'left_wrist_0_rgb': 'wrist: sim wrist | real cam0',
                                            'right_wrist_0_rgb': 'lower: sim lower | real cam1 top_left'},
                         'action_semantics': 'joints 0-5 absolute targets (rad), gripper target width (m)'})
    return dataclasses.replace(cfg, **overrides)
