"""Deployment-specific inputs for the three-view basket checkpoint."""
import json
import math
from collections.abc import Mapping
from pathlib import Path

from rtc_piper.hardware import apply_hardware_limits


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 's600/config.json'
BASKET_TASKS = ('put_into_basket', 'take_out_of_basket')
MODEL_ID = 'pi05_piper_basket_2000'
BACKEND = 's600-bpu'


def load(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    for key in ('runtime_root', 'protocol_dir', 'model_dir'):
        data[key] = (path.parent / Path(data[key]).expanduser()).resolve()
    sample = data.get('warmup_sample', data['model_dir'] / 'basket_samples.npz')
    data['warmup_sample'] = (path.parent / Path(sample).expanduser()).resolve()
    if set(data['task_texts']) != set(BASKET_TASKS) or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in data['task_texts'].values()
    ):
        raise ValueError('Provide the training prompt for each basket task')
    ports = [data[key] for key in ('policy_port', 'runtime_port')]
    if any(type(port) is not int or not 1024 <= port <= 65535 for port in ports) or ports[0] == ports[1]:
        raise ValueError('Choose two distinct localhost ports above 1023')
    return data


def control_settings(data):
    reference = json.loads((ROOT / 'config.example.yaml').read_text())
    rtc = data['rtc']
    if not isinstance(rtc, Mapping) or set(rtc) != {
        'chunk_smoothing_horizon', 'chunk_smoothing_steps', 'command_filter_tau_s',
    }:
        raise ValueError('Expected the three S600 RTC tuning parameters')
    horizon, steps = (rtc[name] for name in ('chunk_smoothing_horizon', 'chunk_smoothing_steps'))
    tau = rtc['command_filter_tau_s']
    if (type(horizon) is not int or not 18 <= horizon <= 50 or type(steps) is not int
            or not 2 <= steps <= horizon or not .01 <= tau <= .2):
        raise ValueError('Invalid S600 RTC overlap, blend length or filter')
    force = data['gripper_force_n']
    if not 0 < force <= 3:
        raise ValueError('The AGX gripper target force must be in (0, 3] N')
    settings = dict(reference, **rtc)
    settings.update(model_name='pi05', model_step=2000, checkpoint_index=2000, checkpoint=str(data['model_dir']),
                    inference_backend=BACKEND, policy_model=MODEL_ID, policy_raw_camera_frames=True,
                    policy_port=data['policy_port'], channel=data['channel'], adapter_serial=data['adapter_serial'],
                    cameras={name: data['cameras'][name] for name in ('cam0', 'cam1', 'cam2')},
                    camera_resolution=tuple(data['camera_resolution']),
                    lock_file=str(ROOT / f'logs/.{data["channel"]}.lock'),
                    action_horizon=50, execution_mode='rtc', chunk_smoothing_method='cosine_blend',
                    gripper_force_n=force)
    return apply_hardware_limits(settings, reference['hardware_limits_cache'])


def home_state(data):
    angles = data['home_joint_deg']
    if len(angles) != 6 or not all(math.isfinite(angle) for angle in angles):
        raise ValueError('Provide six finite home joint angles')
    return [math.radians(angle) for angle in angles] + [0.0]
