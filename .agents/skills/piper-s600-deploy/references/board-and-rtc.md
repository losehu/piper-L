# Board deployment and RTC evaluation

## Runtime and entry points

On the S600, build the official OELLM 2.0 aarch64 Pi0.5 demo from the matching SDK/case. Use its `build_demo.sh` and matching runtime `lib/`. The Python adapter uses the official `vla_client/protocol.py` from the case's `case_client/client/`. The board config expects `runtime_root/examples/vla_demo/pi0/dist/vla_sdk_demo`, its plugin in the same `dist/`, the matching shared libraries in `runtime_root/lib/`, and `protocol_dir/vla_client/protocol.py`. Both the OpenPI/WebSocket and OELLM SDK endpoints bind to loopback. The model service opens no motion devices.

From `deployment/` on the board:

```bash
python3.12 -m venv .s600-venv
.s600-venv/bin/python -m pip install -r s600/requirements.txt
cp -n s600/config.example.json s600/config.json
```

Set the SDK paths, model bundle, three RealSense serials, and the USB-CAN adapter's actual `ID_SERIAL` in `s600/config.json`. Recorded inputs default to `model_dir/basket_samples.npz`. For an existing installation that stores the NPZ elsewhere, set the optional `warmup_sample` path. Match the camera serials to their physical training roles. Bring up the chosen SocketCAN interface at 1 Mbps only after verifying the adapter identity. The home angle `[-90, 0, 0, 0, 0, 0]` is a software target. J1 carries the −90° offset, while the observed J2 firmware limits were 0°–180°.

Keep one model service. Run it in a separate terminal with `./run_pi05_s600.sh serve`, or adapt `s600/pi05-s600-policy.service.example` to the board user and checkout and install it as a systemd service. Check `http://127.0.0.1:8000/healthz` after warmup (use your configured port).

```bash
./run_pi05_s600.sh check --task put_into_basket
./run_pi05_s600.sh check --task take_out_of_basket
./run_pi05_s600.sh sensors --task take_out_of_basket
```

`check` replays private saved observations into the service and runs the shared RTC/smoother in memory. `sensors` verifies synchronized camera/feedback, reads the firmware angle limits with six read-only queries, and exercises inference without motion. Check that capture-to-result latency fits 250 ms. Start a physical task from its interactive terminal only when requested.

```bash
./run_pi05_s600.sh run --task take_out_of_basket
```

For the other task choose `put_into_basket`. In the controlling terminal, Escape, Space, or Ctrl+C latches the independent firmware damping stop. Bring the arm into a supported condition before recovery from a latched stop. Confirm the arm's reported state after stopping.

## Measure latency consistently

For an internal BPU benchmark, first confirm there is no active rollout and release the idle resident BPU worker. Run the SDK benchmark with the same bundle. Two warmups are excluded from the ten measured inputs.

```bash
PYTHONPATH="$PWD:$PWD/vendor/openpi/src:$PWD/vendor/openpi/packages/openpi-client/src" \
  .s600-venv/bin/python -m s600.benchmark
```

Restore the resident policy service before the controller check. Record internal `Total`, policy request RTT, and capture-to-result age separately. The measured S600 example was 146.61 ms internal P50 and 146.75 ms P95. A later live run showed about 211 ms median capture-to-action age, which is the number that determines how much old action remains at the handoff.

## Tune the transition with historical actions

The deployed parameters are an 18-frame executable prefix at 30 Hz, 120 Hz interpolation, a 34-frame forecast reference for a 22-frame cosine blend, and a continuous two-pole filter with `tau=0.145 s`. Set the tunable values in the board config's `rtc` object. The 34-frame reference does not extend the executable prefix. Keep the original joint caps at 60°/s for J1–J3 and 90°/s for J4–J6 in comparative tests. The basket profile requests up to 3.0 N of gripper force.

Use the private `logs/policy_chunks_*.npz` produced by a real run, together with `logs/last_policy_run.json` and `logs/last_can_trace.json`. Check capture-to-result times, command timing, firmware clipping and angle feedback. Copy the board config before tuning for use as the replay baseline. To recover an earlier baseline, fill its three `rtc` fields from that run’s `execution_settings` and use the same home pose. Use the change between consecutive forecasts at the same action timestamp and the actual change after the blended handoff. If the jitter comes from the junction, rank changes by handoff metrics with identical caps.

```bash
PYTHONPATH="$PWD" .s600-venv/bin/python -m s600.replay \
  --baseline /path/to/baseline.json --candidate s600/config.json \
  /path/to/private/policy_chunks.npz
```

The replay also runs off-board from `deployment/` with `PYTHONPATH="$PWD"`,
a Python environment with NumPy, and the same config and recordings. Use `--limits /path/to/firmware_limits_live.json` to replay with the recorded
hardware bounds. Otherwise the replay uses the example limits. The action time
axis starts at the first capture. The simulated 120 Hz loop begins at the first
result arrival and stops at the first exhausted executable prefix, as the live
controller does.

For the logged S600 example, 16 → 22 blend frames and 28 → 34 reference frames with equal speed caps reduced the P95 handoff-induced velocity change from 77.28 to 38.51°/s and from 47.47 to 23.71°/s in two recordings. The comparison used 1,536 handoffs, a fixed 145 ms filter, and the same observation and action timings. Treat offline smoothness separately from real closed-loop motion and task success.

## Diagnose startup refusal

On CAN feedback `0x2A1`, byte 0 is the control mode, byte 1 arm status, byte 2 the motion mode, and byte 3 teaching status. CAN/MOVEJ ready is control mode 1, arm status 0, motion mode 1, with all six drivers enabled. Teaching active or playback blocks the reset/motion path. Read feedback and check the physical teaching indicator, then follow the manual for leaving teach mode. Teach-ended status 2 is allowed. A timeout while the arm reports teaching cannot be fixed by relaxing the startup watchdog.

[AgileX PiPER status codes](https://github.com/agilexrobotics/piper_ros) · [AGX gripper force API](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/effector/agx_gripper/agx_gripper_api.md)
