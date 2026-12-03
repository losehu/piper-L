"""Measure internal S600 BPU inference on private prerecorded inputs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from s600.serve import camera_inputs, recorded_observations, runtime_model_config
from s600.settings import DEFAULT_CONFIG, load


PROFILE = re.compile(r'\[(Preproc|Visual|LM|Action|Postproc|Total)\]\s*:\s*([\d.]+)\s*ms')
WARMUP, MEASURED = 2, 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load(args.config)
    dist = config['runtime_root'] / 'examples/vla_demo/pi0/dist'
    env = dict(os.environ, LD_LIBRARY_PATH=f'{dist}:{config["runtime_root"] / "lib"}',
               HB_DNN_USER_DEFINED_L2M_SIZES='6:6:6:6')
    samples = recorded_observations(config)
    with tempfile.TemporaryDirectory(prefix='s600-pi05-benchmark-') as temp:
        path = Path(temp)
        for i in range(WARMUP + MEASURED):
            observation = samples[i % len(samples)]
            folder = path / 'input' / f'{i:02d}'
            folder.mkdir(parents=True)
            for index, (_, rgb) in enumerate(camera_inputs(observation)):
                rgb.transpose(2, 0, 1).tofile(folder / f'image_{index}_224x224.bin')
            (folder / 'prompt.txt').write_text(observation['prompt'])
            np.asarray(observation['state'], dtype='<f8').tofile(folder / 'state.bin')
        model = path / 'model.json'
        model.write_text(json.dumps(runtime_model_config(config)))
        launch = path / 'launch.json'
        launch.write_text(json.dumps(dict(
            default_mode='local', modes=['local'],
            io=dict(input_dir=str(path/'input'), output_dir=str(path/'output'), multi_chunk=True,
                    reset_filter_first=True),
            demo=dict(infer_nums=1, image_count=3, language_count=1, state_count=1))))
        run = subprocess.run([str(dist / 'vla_sdk_demo'), '--oellm_config', str(model),
                              '--demo_config', str(launch), '--mode', 'local'],
                             env=env, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             timeout=180, text=True)
        if run.returncode:
            raise RuntimeError(run.stdout[-8000:])
        profiles = {}
        for stage, value in PROFILE.findall(run.stdout):
            profiles.setdefault(stage.lower(), []).append(float(value))
        if len(profiles.get('total', ())) != WARMUP + MEASURED:
            raise RuntimeError('SDK did not report a complete internal latency profile')
        for i in range(WARMUP + MEASURED):
            actions = np.fromfile(path / 'output' / f'{i:02d}' / 'action.bin', dtype='<f8')
            if actions.size != 50 * 7 or not np.isfinite(actions).all():
                raise RuntimeError(f'Invalid action file at sample {i}')
    quantiles = {stage: dict(zip(('p50', 'p95'), map(float, np.percentile(values[WARMUP:], [50, 95]))))
                 for stage, values in profiles.items()}
    print(json.dumps(dict(warmups=WARMUP, measurements=MEASURED, stage_ms=quantiles), indent=2))


if __name__ == '__main__':
    main()
