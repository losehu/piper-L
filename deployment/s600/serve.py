"""Serve the resident S600 BPU model using the ARM OpenPI client contract."""
import argparse
import asyncio
import json
import logging
import os
import socket
import struct
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi_client.image_tools import resize_with_pad

from s600.settings import BACKEND, BASKET_TASKS, DEFAULT_CONFIG, MODEL_ID, ROOT, load


def recorded_observations(config):
    prompts = config['task_texts']
    with np.load(config['warmup_sample'], allow_pickle=False) as sample:
        return [
            dict(prompt=prompts[task], **{
                key: sample[f'{task}_{key}'] for key in ('cam0', 'cam1', 'cam2', 'state')
            })
            for task in BASKET_TASKS
        ]


def camera_inputs(observation):
    for camera in ('cam1', 'cam0', 'cam2'):
        image = np.asarray(observation[camera])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f'Invalid RGB frame for {camera}')
        if camera == 'cam2':
            image = np.ascontiguousarray(np.rot90(image, k=-1))
        rgb = resize_with_pad(image, 224, 224)
        yield camera, rgb


def runtime_model_config(config):
    bundle = config['model_dir']
    runtime = json.loads((bundle / 'runtime.json').read_text())
    runtime['model'].update(work_path=str(bundle), norm_stats_path=str(bundle / 'norm_stats.json'))
    return runtime


class BpuEndpoint:
    def __init__(self, protocol, port):
        self.protocol = protocol
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(('127.0.0.1', port))
        self.listener.listen(1)
        self.listener.settimeout(.5)
        self.connection = None
        self.sequence = 0

    def wait_for_runtime(self):
        try:
            self.connection, _ = self.listener.accept()
        except TimeoutError:
            return False
        self.connection.settimeout(.45)
        return True

    def infer(self, observation, reset=False):
        if self.connection is None:
            raise RuntimeError('S600 BPU worker is disconnected')
        self.sequence += 1
        payload = self.protocol.encode_request(observation, self.sequence, reset=reset)
        self.connection.sendall(struct.pack('>I', len(payload)) + payload)
        length, = struct.unpack('>I', self.protocol.recv_exact(self.connection, 4))
        # The SDK sends the length and response separately on Linux.
        if hasattr(socket, 'TCP_QUICKACK'):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
        if not 1 <= length <= 8192:
            raise RuntimeError('Invalid BPU response length')
        return self.protocol.decode_response(self.protocol.recv_exact(self.connection, length))

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.listener.close()


class BpuPolicy:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.failed = False
        self.first = True

    def infer(self, observation):
        if self.failed:
            raise RuntimeError('S600 inference worker failed')
        state = np.asarray(observation['state'], dtype=np.float64)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError('Expected a finite seven-dimensional state')
        prompt = observation['prompt']
        if not isinstance(prompt, str) or not prompt or len(prompt) > 1024:
            raise ValueError('Invalid policy prompt')
        request_id = int(observation.get('request_id', 0))
        observed_at = float(observation.get('observed_at', 0))
        if not np.isfinite(observed_at):
            raise ValueError('Invalid observation timestamp')
        payload = {'state': state, 'prompt': prompt}
        for camera, rgb in camera_inputs(observation):
            # The official network encoder accepts BGR and emits RGB CHW.
            payload['observation.images.' + camera] = rgb[:, :, ::-1]
        try:
            actions = np.asarray(self.endpoint.infer(payload, reset=self.first)['actions'],
                                 dtype=np.float32)
            if actions.shape != (50, 7) or not np.isfinite(actions).all():
                raise RuntimeError('BPU did not return finite 50x7 actions')
        except Exception:
            self.failed = True
            raise
        self.first = False
        return dict(actions=actions, request_id=request_id, observed_at=observed_at)


async def serve(server, worker, policy):
    task = asyncio.create_task(server.run())
    try:
        while not task.done():
            if worker.poll() is not None or policy.failed:
                raise RuntimeError('S600 BPU worker exited or failed')
            await asyncio.sleep(.2)
        await task
    finally:
        task.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    config = load(parser.parse_args().config)
    sys.path.insert(0, str(config['protocol_dir']))
    from vla_client import protocol

    runtime = config['runtime_root']
    dist = runtime / 'examples/vla_demo/pi0/dist'
    bundle = config['model_dir']
    runtime_config = runtime_model_config(config)
    (ROOT / 'logs').mkdir(exist_ok=True)
    model = ROOT / 'logs/s600_runtime_model.json'
    model.write_text(json.dumps(runtime_config))
    launch = ROOT / 'logs/s600_policy_runtime.json'
    launch.write_text(json.dumps(dict(
        default_mode='network', modes=['network'],
        demo=dict(image_count=3, language_count=1, state_count=1),
        network=dict(server_ip='127.0.0.1', server_port=config['runtime_port'], timeout=120),
    )))
    env = dict(os.environ, LD_LIBRARY_PATH=f'{dist}:{runtime / "lib"}',
               HB_DNN_USER_DEFINED_L2M_SIZES='6:6:6:6')
    endpoint = BpuEndpoint(protocol, config['runtime_port'])
    worker = None
    try:
        worker = subprocess.Popen([str(dist / 'vla_sdk_demo'), '--oellm_config', str(model),
                                   '--demo_config', str(launch), '--mode', 'network', '--no-metric'],
                                  cwd=ROOT, env=env)
        startup_deadline = time.monotonic() + 120
        while not endpoint.wait_for_runtime():
            if worker.poll() is not None or time.monotonic() >= startup_deadline:
                raise RuntimeError('S600 BPU worker did not initialize')
        policy = BpuPolicy(endpoint)
        samples = recorded_observations(config)
        timings = []
        for sample in samples * 2:
            before = time.monotonic()
            policy.infer(sample)
            timings.append(time.monotonic() - before)
        metadata = dict(model=MODEL_ID, training_updates=2000,
                        checkpoint=str(bundle), source_checkpoint_index=2000,
                        action_horizon=50, physical_action_dim=7, fps=30, robot='piper_l',
                        action_semantics='absolute joint radians and gripper metres',
                        backend='bpu', inference_backend=BACKEND, warmed_up=True,
                        warm_p95_s=float(np.percentile(timings[1:], 95)))
        logging.info('S600 policy ready: %s', metadata)
        server = WebsocketPolicyServer(policy, host='127.0.0.1', port=config['policy_port'], metadata=metadata)
        asyncio.run(serve(server, worker, policy))
    finally:
        endpoint.close()
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
