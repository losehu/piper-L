"""Bind the existing ARM RTC controller to the verified local S600 hardware."""
from functools import partial
import json
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from openpi_client.image_tools import resize_with_pad
from rtc_piper.observations import CaptureBank, RealSense
from rtc_piper.cli import execute
from rtc_piper.control import wait_ready
from rtc_piper.hardware import SdkArm, apply_hardware_limits, follower_lock, read_hardware_limits
from rtc_piper.policy import CommandSmoother, Timeline
from rtc_piper.safety import Guard, damped_stop


from s600.settings import ROOT


class LocalCaptureBank(CaptureBank):
    def image(self, name, stamp, arrived, rgb):
        if name == 'cam2':
            # Pad in the training orientation and let the service apply the rotation.
            oriented = np.ascontiguousarray(np.rot90(rgb, k=-1))
            rgb = np.ascontiguousarray(np.rot90(resize_with_pad(oriented, 224, 224), k=1))
        else:
            rgb = resize_with_pad(rgb, 224, 224)
        super().image(name, stamp, arrived, rgb)


class LocalCameras(RealSense):
    def check(self):
        super().check()
        for name, info in self.diagnostics().items():
            speed = info['usb_type']
            if speed is not None and not speed.startswith('3'):
                raise RuntimeError(f'S600 {name} did not negotiate USB 3')


def check_follower(settings):
    channel = settings['channel']
    adapter = settings['adapter_serial']
    cameras = list(settings['cameras'].values())
    if (not re.fullmatch(r'can[0-9]+', channel) or not adapter or adapter.startswith('SET_')
            or len(set(cameras)) != 3 or any(not serial.isdigit() for serial in cameras)):
        raise ValueError('Configure the local USB-CAN adapter and all three RealSense serials')
    properties = subprocess.check_output(
        ['udevadm', 'info', '-q', 'property', '-p', '/sys/class/net/' + channel], text=True)
    if ('ID_SERIAL=' + adapter not in properties.splitlines()
            or 'ID_USB_DRIVER=gs_usb' not in properties.splitlines()):
        raise RuntimeError('S600 follower USB-CAN identity mismatch')
    link, = json.loads(subprocess.check_output(['ip', '-j', '-details', 'link', 'show', channel]))
    can = link['linkinfo']['info_data']
    if ('UP' not in link['flags'] or can.get('bittiming', {}).get('bitrate') != 1_000_000
            or can.get('state') in ('BUS-OFF', 'STOPPED')):
        raise RuntimeError('S600 follower CAN must be up at 1 Mbps')


def terminal_guard(channel, policy_timeout_s):
    return Guard(channel, policy_timeout_s=policy_timeout_s,
                 stop_action=partial(damped_stop), terminal_only=True)


def run(settings, reference, connect_policy):
    if not sys.stdin.isatty():
        raise RuntimeError('Run live motion from an interactive S600 terminal')
    check_follower(settings)
    execute(settings, bank=LocalCaptureBank(settings['cameras']), camera_type=LocalCameras,
            starts=[reference['home_rad']], policy_factory=connect_policy,
            interface_check=check_follower, guard_factory=terminal_guard)


def sensors(settings, reference, connect_policy):
    bank = LocalCaptureBank(settings['cameras'])
    arm = cameras = client = None
    # This guard is permanently unarmed. The SDK send gate rejects motion TX.
    guard = SimpleNamespace(armed=SimpleNamespace(value=False), check=lambda: None)
    with follower_lock(settings):
        check_follower(settings)
        limits = read_hardware_limits(settings)
        settings = apply_hardware_limits(settings, limits)
        try:
            arm = SdkArm(settings, bank, guard)
            cameras = LocalCameras(settings, bank)
            _, _, status, enabled, obs = wait_ready(arm, cameras, bank, guard, seconds=15)
            client = connect_policy(settings)
            started = time.monotonic()
            home = np.asarray(reference['home_rad'])
            timeline = Timeline(ROOT, settings, obs.t, initial_action=home)
            smoother = CommandSmoother(home, settings)
            latencies = []
            for _ in range(10):
                _, _, _, _, obs = wait_ready(arm, cameras, bank, guard)
                actions = client.infer(obs, settings['prompt'])
                answered = time.monotonic()
                timeline.enqueue(actions, obs.t, answered)
                target = timeline.target(answered)
                if target is None or not np.isfinite(smoother.step(target, 1 / settings['control_hz'])).all():
                    raise RuntimeError('Live observations produced no valid RTC command')
                latencies.append((answered - obs.t) * 1000)
            report = dict(status='passed', task=settings['basket_task'], samples=len(latencies),
                          control_frames_sent=0,
                          arm_status=status, enabled=enabled, cameras=cameras.diagnostics(),
                          firmware_limits=limits, capture_p95_ms=float(np.percentile(latencies, 95)),
                          capture_max_ms=max(latencies), elapsed_s=time.monotonic()-started)
            output = ROOT / 'logs' / f"s600_live_sensors_{settings['basket_task']}.json"
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2), flush=True)
        finally:
            if client is not None:
                client.close()
            if cameras is not None:
                cameras.close()
            if arm is not None:
                arm.close()
