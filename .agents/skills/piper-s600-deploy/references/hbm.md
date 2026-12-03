# Prepare and compile HBM

Run the host stages from the repository's `deployment/` directory on an x86-64 Linux machine. Use a dedicated environment matching the D-Robotics OELLM 2.0 S600 SDK, including its host wheels and compiler. Use a compatible OpenPI conversion environment for the JAX export, with `h5py` and `Pillow` for the sample-preparation step. Calibration and fake-quant evaluation use CUDA. HBM graph compilation uses the host CPU and RAM, including when that host has an H100.

If a verified step-2000 bundle with `basket_samples.npz` is already available, use it and skip export and compilation. A fresh build needs the private three-camera basket train/validation recordings in addition to the checkpoint and SDK. Set these paths from the actual environment.

| Variable | Input |
| --- | --- |
| `CKPT` | Private basket step-2000 checkpoint directory with `params/` and `assets/piper_basket_train/norm_stats.json` |
| `DATASET` | Private training/validation split directory |
| `CASE` | Official Pi0.5 S600 case with `host/prep_pi05.py`, `host/calib_no_grad.py`, and `configs/*template.json` |
| `HOST_SDK` | OELLM host SDK prepared as described by the matching official case |
| `TOKENS` | PaliGemma `tokenizer.model` and matching `tokenizer.json` / `tokenizer_config.json` from authorized model assets |
| `WORK` | Absolute local scratch path outside tracked files |

## Stage private inputs

The manifest `DATASET_MANIFEST.json` contains `task_texts` and a `segments` array. Each entry has `source_file` relative to `DATASET/source`, `source_id`, `task`, `partition` (`train` or `val`), and integer `start` / exclusive `end` frame indices. Each HDF5 contains `observations/qpos`, `observations/images/cam0` through `cam2`, and `action`. Each episode stores `observations/qpos` and `action` as `T × 7` arrays. The script reads one measured state and slices 50 consecutive rows of absolute action. Each camera frame is HWC RGB, an encoded image byte string, or a one-dimensional encoded `uint8` array. The preparation script stages 15 training and 6 validation observations per task. It also produces the private `basket_samples.npz` recorded-input fixture used by the board.

Use the original two training prompts in the manifest and board config. Compare token IDs against the original PaliGemma tokenizer for both prompts with a real quantile-normalized state before deploying a tokenizer from a different package. The helper is `python -m s600.verify_tokenizer --config /path/to/board-config.json` with the prepared bundle, `sentencepiece`, and `tokenizers`. Run it in an environment with the policy dependencies on the Python path.

```bash
export PYTHONPATH="$PWD:$PWD/vendor/openpi/src:$PWD/vendor/openpi/packages/openpi-client/src"
python -m s600.export_jax "$CKPT" "$WORK/converted"
python -m s600.prepare_inputs "$DATASET" "$CKPT" "$WORK/prepared" \
  --case "$CASE" --safetensors "$WORK/converted/model.safetensors" \
  --tokenizer "$TOKENS/tokenizer.model"
```

The checkpoint-to-SafeTensors script uses the vendored OpenPI converter and its Pi0.5 weights layout. Install that OpenPI environment and the required Transformers replacements as described by the vendor checkout. If the verified BF16 conversion already exists, use its SafeTensors file directly.

## Build and verify

In the official OELLM environment, select an available CUDA device for calibration. The helper uses the official calibration entry point and compiler on the prepared `performance` case. It keeps separate completion markers and an exclusive build lock. Use a fresh prepared directory after changing the checkpoint, tokenizer, calibration samples, or compiler options.

```bash
bash s600/build_hbm.sh "$WORK/prepared" "$HOST_SDK" "$CASE"
python -m s600.bundle assemble "$WORK/prepared" "$TOKENS" "$WORK/bpu_model_002000"
python -m s600.bundle verify "$WORK/bpu_model_002000"
```

For a first conversion, run the SDK float and fake-quant evaluation against the prepared validation split. Compare the BF16 conversion and quantized action outputs against the original JAX checkpoint with the same inputs and fixed noise. Review physical-space error for all joints and the gripper. A fast model with mismatched camera roles or normalization is a deployment failure.

Confirm one linked HBM per vision/language/action role, with vision compiled for one core per camera and language/action for four cores each. A progress percentage can be for a single graph. The earlier x86 build ran about 2 h 3 min and produced 4.21 GB of uncompressed HBM. Treat transfer and board timing as separate measurements.

Transfer to a new, private staging directory over the user's existing SSH route, using a resumable transfer such as `rsync -P`. Preserve the checksum manifest. With a constrained jump connection, compress first and resume the compressed transfer. If a single stream repeatedly resets, preserve partial data as fixed ranges of the compressed file and resume each from its existing size. Stay on the agreed route, reuse an SSH master where it is stable, and start with a small number of paced streams. Reassemble in byte order and verify the decompressed files against the original manifest. Verify on the S600 using `python -m s600.bundle verify /path/to/staged_bundle` before updating `model_dir` and restarting an idle policy service. Leave the live model directory in place until the replacement verifies.

[D-Robotics S600 toolchain and reference latency](https://d-robotics.github.io/rdk_s_doc/Advanced_development/toolchain_development/LLM_Toolchain/rdk_s600/s600_LLM_Toolchain_v1_0_5/) · [Official Pi0.5 case and toolchain assets](https://d-robotics.github.io/case_doc/advanced/pi0_pi05/pi05/)
