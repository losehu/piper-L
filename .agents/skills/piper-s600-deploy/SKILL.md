---
name: piper-s600-deploy
description: Deploy the three-camera Piper-L basket π0.5 checkpoint on an RDK S600 BPU, rebuild or verify its D-Robotics HBM bundle, and diagnose inference latency, RTC chunk handoffs, or CAN/MOVEJ startup. Use for S600 basket deployment and tuning, including put_into_basket and take_out_of_basket.
---

# Piper-L on RDK S600

Use the board code in `deployment/s600/` and the shared RTC controller in `deployment/rtc_piper/`. The S600 entry point is `deployment/run_pi05_s600.sh`; the other deployment entry points use their own model and hardware profiles.

- For checkpoint export, calibration, HBM build, transfer, or verification, read [references/hbm.md](references/hbm.md).
- For board installation, latency measurement, hardware preflight, or changes to RTC, read [references/board-and-rtc.md](references/board-and-rtc.md).

## Model and control contract

The deployed basket checkpoint is step 2000. Model input order is base `cam1`, wrist `cam0`, then `cam2` rotated clockwise 90°. Resize with OpenPI's pad-to-square transform. The seven measured values are absolute joint radians and gripper width in metres. The model predicts six joint deltas and an absolute gripper width. OELLM applies the original quantile stats and adds the measured joints before returning a finite 50 × 7 absolute action chunk. Keep the three camera roles, normalization, action semantics, and ten denoising steps consistent when rebuilding.

OELLM keeps the HBM resident and runs the model. The Python controller owns RTC, timestamp alignment, chunk blending, the output filter, and the stop watchdog. Run `check` with saved observations before using `sensors` to verify live inputs without motion. A physical rollout through `run` intentionally enables and moves the arm, so start it only when requested and from an interactive terminal.

## When the arm shakes at chunk handoffs

Replay the recorded policy chunks with identical joint speed caps, starting pose, and recorded capture/arrival times. Compare the change introduced by a handoff over the next four action intervals and check that the executable prefix still expires. Adjust the overlap/reference horizon first. Additional old forecast frames influence the blend only when a fresh result arrives. The 18-frame executable window and 250 ms response age limit continue to govern execution.

If CAN/MOVEJ enable confirmation times out, inspect `0x2A1` and the six driver status frames before changing timing. `ctrl_mode=2` or an active `teach_status` indicates teaching owns the arm. The S600 launcher checks this before resetting. Hardware mode changes and retries should follow actual feedback.

Keep checkpoints, SDK distributions, HBM files, camera/adapter identities, private host settings, observations, and recordings in local storage. Commit only source, templates, and synthetic fixtures.
