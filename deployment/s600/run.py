"""Use the ARM basket controller with the S600 policy service."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from rtc_piper.observations import NotReady, Observation
from rtc_piper.policy import Client, CommandSmoother, Producer, Timeline


from s600.settings import BASKET_TASKS, DEFAULT_CONFIG, ROOT, control_settings, home_state, load


def connect_policy(settings, guard=None, owns_hardware_lock=False):
    deadline = time.monotonic() + 20
    while True:
        if guard is not None:
            guard.check()
        try:
            return Client(settings)
        except (ConnectionRefusedError, TimeoutError) as error:
            if time.monotonic() >= deadline:
                raise RuntimeError('S600 policy service did not become ready') from error
            time.sleep(.1)


def check(settings, reference, task, config):
    with np.load(config['warmup_sample'], allow_pickle=False) as saved:
        state = saved[f'{task}_state']
        images = {camera: saved[f'{task}_{camera}'] for camera in ('cam0', 'cam1', 'cam2')}

    client = connect_policy(settings)
    samples = 12
    offered = 0
    minimum_period = 1 / settings['fps']
    epoch = time.monotonic()
    capture = epoch - minimum_period

    def new_observation():
        nonlocal offered, capture
        now = time.monotonic()
        if offered >= samples or now - capture < minimum_period:
            raise NotReady('Waiting for next replay frame')
        offered += 1
        capture = now
        return Observation(capture, state, images, np.full(4, capture))

    home = np.asarray(reference['home_rad'])
    timeline = Timeline(ROOT, settings, epoch, initial_action=home)
    smoother = CommandSmoother(home, settings)
    guard = SimpleNamespace(stop=SimpleNamespace(value=0), policy_time=SimpleNamespace(value=epoch))
    producer = Producer(client, new_observation, timeline, guard, settings['prompt'])
    dt = 1 / settings['control_hz']
    frames = 0
    deadline = epoch + 10
    try:
        producer.thread.start()
        control_tick = time.monotonic()
        # Drain the final accepted prefix using the same 120 Hz runtime timeline.
        while time.monotonic() < deadline and not guard.stop.value:
            now = time.monotonic()
            if now < control_tick:
                time.sleep(control_tick - now)
                now = time.monotonic()
            target = timeline.target(now)
            if target is not None:
                if not np.isfinite(smoother.step(target, dt)).all():
                    raise RuntimeError('Nonfinite command after smoothing')
                frames += 1
            elif producer.stats['accepted_chunks'] == samples:
                break
            control_tick = max(control_tick + dt, now)
    finally:
        guard.stop.value = 1
        producer.thread.join(timeout=3)
        client.close()
    if (producer.error or producer.stats['accepted_chunks'] != samples or frames == 0
            or producer.stats['boundary_smoothed_chunks'] != samples):
        raise RuntimeError(producer.error or f'Incomplete RTC replay: {producer.stats}')
    measured = np.asarray(producer.latencies[2:]) * 1000
    report = dict(status='passed', task=task, hardware_opened=False, metadata=client.metadata,
                  rtc={key: settings[key] for key in config['rtc']},
                  execute_horizon=settings['execute_horizon'], gripper_force_n=settings['gripper_force_n'],
                  warm_p50_ms=float(np.median(measured)),
                  warm_p95_ms=float(np.percentile(measured, 95)),
                  accepted_chunks=producer.stats['accepted_chunks'],
                  smoothed_chunks=producer.stats['boundary_smoothed_chunks'], command_frames=frames)
    output = ROOT / 'logs' / f's600_live_check_{task}.json'
    pending = output.with_suffix('.tmp')
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(output)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'sensors', 'run'), default='check', nargs='?')
    parser.add_argument('--task', choices=BASKET_TASKS, default=BASKET_TASKS[0])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load(args.config)
    settings = control_settings(config)
    settings.update(prompt=config['task_texts'][args.task], basket_task=args.task)
    reference = {'home_rad': home_state(config)}
    (ROOT / 'logs').mkdir(exist_ok=True)
    if args.mode == 'check':
        check(settings, reference, args.task, config)
    else:
        from s600 import hardware
        live = hardware.sensors if args.mode == 'sensors' else hardware.run
        live(settings, reference, connect_policy)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from None
