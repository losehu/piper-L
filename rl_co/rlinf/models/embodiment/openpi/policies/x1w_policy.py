"""X1W (wheel-legged robot + Piper-L arm, takeaway bag into / out of the rear basket) transforms for RLinf.

A port of the JAX training transforms in x1w_sim2real_pi05_20261203/code/x1w_config.py. They must stay identical, or
the RL policy sees different inputs from the SFT policy it was initialized with:
  camera slots  base_0_rgb <- head (already upright), left_wrist_0_rgb <- wrist, right_wrist_0_rgb <- lower
  state/action  7-d: j1..j6 (rad) + gripper width (m)
  actions       joints 0-5 are deltas w.r.t. the current state, the gripper target stays absolute
All three images are real (no masked/padded slot), unlike the LIBERO example this is modelled on.
"""

import dataclasses

import einops
import numpy as np
from openpi import transforms

ACTION_DIM = 7
# 7 long, exactly as in the SFT config (x1w_config.py): joints 0-5 are deltas, the gripper stays absolute.
# A 32-long mask would be a different transform -- DeltaActions indexes the state by the mask length.
DELTA_MASK = transforms.make_bool_mask(6, -(ACTION_DIM - 6))


def make_x1w_example() -> dict:
    return {
        "observation/state": np.random.rand(ACTION_DIM),
        "observation/head": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/lower": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "Pick up the takeaway bag from the ground and put it into the rear basket.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _pick(data: dict, *names):
    for n in names:
        if n in data:
            return data[n]
    raise KeyError(f"none of {names} in {sorted(data)}")


@dataclasses.dataclass(frozen=True)
class X1wInputs(transforms.DataTransformFn):
    """Dataset / env observation -> model inputs. Accepts both the LeRobot 'observation/x' keys and plain names."""

    model_type: object = None

    def __call__(self, data: dict) -> dict:
        # two callers: the SFT dataset (observation/head|lower|wrist) and the RL env, whose observations RLinf
        # repacks into the generic observation/image | wrist_image | extra_view_image slots.
        head = _parse_image(_pick(data, "observation/head", "head", "observation/image"))
        lower = _parse_image(_pick(data, "observation/lower", "lower", "observation/extra_view_image"))
        wrist = _parse_image(_pick(data, "observation/wrist", "wrist", "observation/wrist_image"))
        state = np.asarray(_pick(data, "observation/state", "state"), dtype=np.float32)
        if state.shape != (ACTION_DIM,):
            raise ValueError(f"state shape {state.shape}, expected ({ACTION_DIM},)")
        inputs = {
            "state": state,
            "image": {"base_0_rgb": head, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": lower},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class X1wOutputs(transforms.DataTransformFn):
    """Model outputs -> the 7 dimensions the robot and the simulator use."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}
