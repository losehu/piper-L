"""Compare two RTC overlap/filter settings using private recorded action chunks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from rtc_piper.hardware import apply_hardware_limits
from rtc_piper.policy import CommandSmoother, Timeline
from s600.settings import control_settings, home_state, load


def measure(path, settings, home):
    fps = settings['fps']
    dt = 1 / settings['control_hz']
    with np.load(path, allow_pickle=False) as record:
        captures, arrivals, actions = (record[name] for name in
                                       ('capture_times', 'arrival_times', 'raw_actions'))
    timeline = Timeline(Path(__file__).resolve().parents[1], settings, captures[0], initial_action=home)
    smoother = CommandSmoother(home, settings)
    clock = arrivals[0]
    handoff_velocity, handoff_position, target_overlap = [], [], []
    times, commands = [], []
    exhausted_at = None
    for capture, arrival, prediction in zip(captures, arrivals, actions, strict=True):
        while clock < arrival:
            target = timeline.target(clock)
            if target is None:
                exhausted_at = clock - captures[0]
                break
            commands.append(smoother.step(target, dt)[:6])
            times.append(clock)
            clock += dt
        if exhausted_at is not None:
            break
        prior = next(iter(timeline.buffer.chunks.items()), None)
        timeline.enqueue(prediction, capture, arrival)
        if prior is None:
            continue
        old_cursor, old_actions = prior
        new_cursor, new_actions = next(iter(timeline.buffer.chunks.items()))
        # Compare the outgoing and incoming predictions at the same four
        # plan intervals immediately after the handoff.
        frames = np.arange(math.ceil((arrival - captures[0]) * fps),
                           math.ceil((arrival - captures[0]) * fps) + 5)
        if (frames[0] < max(old_cursor, new_cursor)
                or frames[-1] >= min(old_cursor + len(old_actions), new_cursor + len(new_actions))):
            continue
        delta = np.degrees(new_actions[frames-new_cursor, :6] - old_actions[frames-old_cursor, :6])
        handoff_velocity.append(np.max(np.abs(np.diff(delta, axis=0) * fps)))
        handoff_position.append(np.max(np.abs(delta)))
        target_overlap.append(min(settings['chunk_smoothing_steps'],
                                  old_cursor + timeline.smoothing_horizon - frames[0]))

    endpoints = np.asarray(commands)
    assert np.isfinite(endpoints).all()
    if len(endpoints) < 20 or not handoff_velocity:
        raise ValueError(f'Recording does not contain enough valid handoffs: {path}')
    speed = np.degrees(np.diff(endpoints, axis=0))/np.diff(times)[:, None]
    accel = np.diff(speed, axis=0)/dt
    jerk = np.diff(accel, axis=0)/dt
    # Controller output during the four-frame handoff window, after filtering.
    frame_times = np.asarray(times)
    centers = np.searchsorted(frame_times[3:], arrivals[1:])
    local_jerk = np.array([np.max(np.abs(jerk[position:position+16]))
                           for position in centers
                           if position + 16 <= len(jerk)
                           and np.max(np.diff(frame_times[position:position+19])) < 1.01 * dt])
    if not len(local_jerk):
        raise ValueError('Recording contains no complete 120 Hz handoff window')
    # Longer reference overlap must still expire at the execution horizon.
    if exhausted_at is None:
        final_cursor = int(round((captures[-1]-captures[0])*fps))
        expiration = captures[0]+(final_cursor+settings['execute_horizon'])/fps
        if timeline.target(expiration-dt/2) is None or timeline.target(expiration+dt/2) is not None:
            raise RuntimeError('Timeline failed its execution expiry check')
    def pp(values):
        return round(float(np.percentile(values, 95)), 3)
    return dict(recording=path.name, handoffs=len(handoff_velocity),
                handoff_velocity_change_p95_deg_s=pp(handoff_velocity),
                handoff_position_change_p95_deg=pp(handoff_position),
                handoff_command_jerk_p95_deg_s3=pp(local_jerk),
                handoff_overlap_median_frames=float(np.median(target_overlap)),
                rollout_motion_deg=round(float(np.abs(speed).sum()*dt), 1),
                prefix_exhausted_at_s=exhausted_at, execution_expiry_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='Baseline board config JSON')
    parser.add_argument('--candidate', type=Path, required=True, help='Candidate board config JSON')
    parser.add_argument('--limits', type=Path, help='Firmware limit JSON saved alongside the recordings')
    parser.add_argument('recordings', type=Path, nargs='+')
    args = parser.parse_args()
    reference, candidate = load(args.baseline), load(args.candidate)
    before, after = map(control_settings, (reference, candidate))
    home = home_state(reference)
    if home != home_state(candidate):
        raise ValueError('Use the same home state for a fair comparison')
    if args.limits:
        limits = json.loads(args.limits.read_text())
        before = apply_hardware_limits(before, limits)
        after = apply_hardware_limits(after, limits)
    home[:6] = np.clip(home[:6], before['policy_command_lower_rad'], before['policy_command_upper_rad'])
    report = dict(limit_source='recorded firmware limits' if args.limits else 'repository example limits',
                  policy_joint_speed_deg_s=before['policy_joint_speed_deg_s'],
                  execution_horizon=before['execute_horizon'],
                  observation_age_limit_ms=1000*before['max_observation_age_s'],
                  recordings=[dict(recording=path.name, baseline=measure(path, before, home),
                                   candidate=measure(path, after, home))
                              for path in args.recordings])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
