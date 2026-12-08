---
name: x1w-sim2real-cotrain
description: Train, extend or re-run the X1W Piper-L π0.5 sim→real comparison (E1–E4b) on the shared H100 box — data preparation, sim/real mixing ratios, the shared validation set, physical-unit metrics, and the plateau-based early stop. Use when adding an experiment to x1w_sim2real/EXPERIMENTS.json, changing how sim and real data are mixed, judging whether a run has converged, or reading its results.
---

# X1W π0.5 sim→real experiments

Code and results live in [`x1w_sim2real/`](../../../x1w_sim2real/); its [README](../../../x1w_sim2real/README.md) has the data layout, the camera mapping, the full result tables and the unit-conversion rules. Read that first — this file covers only how to drive the thing and the traps that cost time.

The run root on the H100 box is `/data/nvme0/lingfang/x1w_sim2real_pi05_20261203` (checkpoints on `/data/nvme1`). It is a **shared lab machine**: check `nvidia-smi` and `ps -u lingfang` before starting, and kill only your own PIDs, by PID — never `pkill -f`, which matches other people's identically-named jobs.

## Adding an experiment

Everything is declarative: add one entry to `EXPERIMENTS.json` and the rest follows. You rarely need to touch the training code.

```jsonc
"e5_my_variant": {
  "train": "train_all",          // train_sim | train_real | train_all | train_mix
  "init": "pi05_base",           // or "best:e1_sim_only" to continue from another run's best
  "steps": 20000,                // cosine decay horizon, not necessarily where it stops
  "batch_size": 128, "peak_lr": 5e-05, "warmup_steps": 1000, "save_interval": 500,
  "stop_metric": "real/action_mae",                      // picks the best checkpoint
  "stop_metrics": ["real/action_mae", "real/flow_loss"], // optional: ALL must plateau to stop
  "min_step": 3000, "window": 4, "rel": 0.02
}
```

Then: `run.py check` (CPU, data assertions) → `run.py smoke --steps 20` → `train.sh <exp> <gpus>`. Copy `pipeline_e4b.sh` for an unattended check → train → re-eval → summary chain. New experiments must also be added to the `EXPS` lists in `summarize.py` and `steps_table.py`, which are hard-coded.

**Keep every knob except the one you are testing identical to the run you compare against**, including the shared `shared_sim_real` norm stats and the validation set — that is the whole point of the setup. Changing `steps` changes the LR schedule even if the run stops early.

### Mixing sim and real

`train_all` pools both domains into one index space, so uniform sampling draws them at their **natural frame ratio** (currently 93.2% sim / 6.8% real). `train_mix` uses `MixDataset`, which gives real `n_sim` slots modulo its length — real is effectively upsampled ~13.6× to reach a fixed `real_frac` (default 0.5). Neither re-weights the loss.

Measured result: the forced 50/50 won on real (6.19° vs 6.97°) because proportional sampling leaves only ~8.7 real frames in a batch of 128. Expect the proportional run to need more steps and still end up worse on real while beating everything on sim. Do not assume "natural ratio" is the fairer or better recipe — report both.

## Deciding when a run has converged

The early stop is in `validation.py::save_and_validate`, evaluated every `save_interval` steps:

> after `step >= min_step`, if the best value over the last `window` evaluations is **not** better than `(1 - rel) ×` the best value before them, stop.

On stop it waits for the checkpoint, prunes everything but the best, writes `results/<exp>_STOPPED.json` and exits 0; `train.sh` treats that as a clean finish. Only `best` and `latest` are ever kept — a checkpoint is ~42 GB.

Use `stop_metrics` (a list) when you want several signals to agree, e.g. the action error and the validation flow loss. Every listed metric must have stalled; any one still improving keeps training. The best checkpoint is always chosen by the scalar `stop_metric`, so runs stay comparable even if their stop rules differ. Setting it only ever delays the stop, never shortens it.

Watch for the real validation flow loss **rising** while the action MAE still creeps down — that is the overfitting signature of an upsampled real split (E4 showed it from step 3000). Judge both before concluding, and prefer the checkpoint where the physical error bottoms out.

## Traps

- **Units.** Anything out of `transform_dataset` or `model.sample_actions` is in the quantile-normalized action space with joints as deltas. Do **not** call that error "degrees" or "mm" — it was mislabelled once. `physical = normalized × (q99 − q01) / 2`, per dimension, converted *before* averaging. `joint_mae_deg` / `gripper_mae_mm` are physical; `action_mae` / `*_norm` are not.
- **Verify the weights really loaded.** The step-0 validation of a `pi05_base` run must reproduce the `pi05_base` row of `results/summary.md` exactly; a run continuing from another experiment (`"init": "best:..."`) must reproduce that experiment's best-checkpoint numbers at step 0. Same validation set, fixed noise, so any mismatch is a loading bug.
- **Backgrounding over ssh.** `cd X && ... && cmd &` keeps ssh hanging until the job ends, because the whole `&&` chain is backgrounded as one subshell holding the output pipe. Use `ssh h100 'cd DIR && source env.sh && { setsid nohup $PY job.py > LOG 2>&1 < /dev/null & }; echo started'` and poll with separate short ssh calls.
- **Process checks over ssh.** `pgrep -f "run.py smoke"` matches the ssh session's own `bash -c`, so it always reports "running". Use `pgrep -f "[r]un.py smoke"` or `kill -0 <PID>`.
- **Export name collisions.** `export_s2r.sh` silently skips an existing directory, and different experiments often share a best step (E3 and E4 were both 5500). Check `export/<name>/dataset/episodes.json`'s `experiment` field before exporting, or the arm quietly runs another experiment's weights.
- **Do not put training and MuJoCo EGL rendering on the same GPU** — at ~72 GB of training memory the render processes get aborted by the GL driver.
