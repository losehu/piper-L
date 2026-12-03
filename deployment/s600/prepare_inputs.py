"""Stage checkpoint 2000's seven-dimensional basket data for OELLM 2.0."""

import argparse
import ast
import io
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def image_array(stored):
    array = np.frombuffer(stored, dtype=np.uint8) if isinstance(stored, bytes) else np.asarray(stored, dtype=np.uint8)
    if array.ndim == 1:
        with Image.open(io.BytesIO(array.tobytes())) as image:
            return np.asarray(image.convert('RGB'))
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f'Unsupported camera image shape {array.shape}')
    return array


def prepare_samples(source, manifest, output, bounds, partition, per_task, warmup=None):
    import h5py
    from openpi_client.image_tools import resize_with_pad

    generator = np.random.default_rng(8000 if partition == 'train' else 8001)
    samples = []
    tasks = manifest['task_texts']
    for task, prompt in sorted(tasks.items()):
        by_episode = {}
        for row in manifest['segments']:
            if row['partition'] == partition and row['task'] == task and row['end'] - row['start'] >= 50:
                by_episode.setdefault(row['source_id'], row)
        episodes = list(by_episode.values())
        if not episodes:
            raise ValueError(f'No {partition} recordings for {task}')
        for offset, position in enumerate(np.linspace(0, len(episodes) - 1, per_task, dtype=int)):
            row = episodes[position]
            frame = row['start'] + (row['end'] - row['start'] - 50) * (offset % 4) // 4
            sample_id = len(samples)
            folder = output / partition / f'{sample_id:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            images = []
            with h5py.File(source / row['source_file'], 'r') as recording:
                raw_state = np.asarray(recording['observations/qpos'][frame], dtype=np.float32)
                actions = np.asarray(recording['action'][frame:frame + 50], dtype=np.float32)
                for slot, camera in enumerate(('cam1', 'cam0', 'cam2')):
                    pixels = image_array(recording[f'observations/images/{camera}'][frame])
                    if warmup is not None and offset == 0:
                        warmup[f'{task}_{camera}'] = pixels.copy()
                    if camera == 'cam2':
                        pixels = np.ascontiguousarray(np.rot90(pixels, k=-1))
                    path = folder / f'image_{slot}.png'
                    Image.fromarray(resize_with_pad(pixels, 224, 224)).save(path)
                    images.append(str(path))
            if raw_state.shape != (7,) or actions.shape != (50, 7):
                raise ValueError('Expected the single-arm basket data')
            if warmup is not None and offset == 0:
                warmup[f'{task}_state'] = raw_state
            low, high = bounds
            normal_state = (raw_state - low) / (high - low + 1e-6) * 2.0 - 1.0
            np.save(folder / 'raw_state.npy', raw_state)
            np.save(folder / 'state.npy', normal_state.astype(np.float32))
            np.save(folder / 'actions.npy', actions)
            np.save(folder / 'noise.npy', generator.normal(size=(50, 32)).astype(np.float32))
            samples.append(dict(id=sample_id, text=prompt, images=images,
                                state=str(folder / 'state.npy'), noise=str(folder / 'noise.npy'),
                                raw_state=str(folder / 'raw_state.npy'), actions=str(folder / 'actions.npy'),
                                task=task, episode=row['source_id'], frame=int(frame)))
    path = output / f'{partition}_samples.json'
    save_json(path, dict(format='vla', version=1, meta=dict(num_views=3, action_dim=32, action_horizon=50),
                         samples=samples))
    return path, len(samples)


def model_config(case):
    program = ast.parse((case / 'host/prep_pi05.py').read_text())
    for statement in program.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'BASE_CONFIG' for target in statement.targets
        ):
            return {**ast.literal_eval(statement.value), 'max_token_len': 200, 'is_pi05': True,
                    'discrete_state_input': True, 'valid_state_dim': 7}
    raise ValueError('Pi05 architecture constants missing from case source')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', required=True, type=Path, help='Official Pi0.5 S600 case directory')
    parser.add_argument('--safetensors', required=True, type=Path, help='BF16 OpenPI conversion output')
    parser.add_argument('--tokenizer', required=True, type=Path, help='Original PaliGemma tokenizer.model')
    args = parser.parse_args()
    dataset, checkpoint, output = (p.resolve() for p in (args.dataset, args.checkpoint, args.output))
    case = args.case.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = output / 'model_002000'
    model.mkdir()
    save_json(model / 'config.json', model_config(case))
    (model / 'model.safetensors').symlink_to(args.safetensors.resolve(strict=True))
    shutil.copy2(args.tokenizer, model / 'tokenizer.model')
    manifest = json.loads((dataset / 'DATASET_MANIFEST.json').read_text())
    norm = output / 'norm_stats.json'
    shutil.copyfile(checkpoint / 'assets/piper_basket_train/norm_stats.json', norm)
    state_stats = json.loads(norm.read_text())['norm_stats']['state']
    bounds = tuple(np.asarray(state_stats[key]) for key in ('q01', 'q99'))
    if any(limit.shape != (7,) for limit in bounds) or not np.all(bounds[1] > bounds[0]):
        raise ValueError('Invalid seven-dimensional quantile normalization')
    calibration, count = prepare_samples(dataset / 'source', manifest, output, bounds, 'train', 15)
    warmup = {}
    evaluation, eval_count = prepare_samples(dataset / 'source', manifest, output, bounds, 'val', 6, warmup)
    np.savez_compressed(output / 'basket_samples.npz', **warmup)

    config = json.loads((case / 'configs/host_template.json').read_text())
    config['model'].update(path=str(model), norm_stats_path=str(norm), valid_state_dim=7, denoise_steps=10, q_config='performance')
    config['calibration'].update(data_path=str(calibration), calibration_step=count,
                                 calib_ckpt_save_path=str(output / 'calib_performance'),
                                 log_path=str(output / 'qconfig'))
    config['evaluation'].update(data_path=str(evaluation), eval_step=eval_count,
                                calib_ckpt_load_path=str(output / 'calib_performance'),
                                result_path=str(output / 'calib_eval_result'), use_quantiles_norm=True,
                                use_delta_joint_actions=False)
    config['evaluation']['vla_eval'].update(dump_dir=str(output / 'eval_dump'), valid_action_dim=7)
    config['compile'].update(hbm_save_path=str(output / 'compile_performance'), cache_path=str(output / 'llm_cache'),
                             calib_ckpt_load_path=str(output / 'calib_performance'))
    config.pop('hbm_rpc_eval', None)
    save_json(output / 'case_performance.yml', config)
    runtime = json.loads((case / 'configs/runtime.template.json').read_text())
    runtime['model'].update(state_size=7, use_rtc=False)
    runtime['interface'].update(raw_state_size=7, raw_action_size=7)
    runtime['processing'].update(use_absolute_action=False, use_quantiles_norm=True,
                                 delta_action_mask=[1, 1, 1, 1, 1, 1, 0])
    save_json(output / 'runtime_basket_template.json', runtime)
    print(f'Prepared {count} training and {eval_count} validation observations in {output}')


if __name__ == '__main__':
    main()
