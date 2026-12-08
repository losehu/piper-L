"""X1W data config for RLinf: the same pipeline the JAX SFT run used, so RL continues from the policy it loaded.

Mirrors x1w_sim2real_pi05_20261203/code/x1w_config.py: X1wInputs -> DeltaActions(joints 0-5), and on the way out
AbsoluteActions -> the 7 dimensions the robot uses. Normalization comes from the checkpoint's own
assets/shared_sim_real, i.e. the stats the SFT policy was trained with -- never recompute them for RL.
"""

import dataclasses
import logging
import os
import pathlib
import sys

import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from typing_extensions import override

from rlinf.models.embodiment.openpi.policies import x1w_policy

# Real demonstrations for the SFT term. They are not a LeRobot dataset: the SFT run stores them as per-episode JPEG
# blobs plus lowdim.npz, and x1w_data.install() hooks openpi's create_torch_dataset so a repo_id of
# "local/x1w_<split>" resolves to that reader. openpi's PyTorch data loader goes through the same function, so RLinf
# picks up exactly the dataset (and the splits) the SFT policy was trained on, with no conversion.
X1W_CODE = os.environ.get("X1W_CODE", "/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code")


def _install_x1w_dataset() -> None:
    if X1W_CODE not in sys.path:
        sys.path.append(X1W_CODE)
    try:
        import x1w_data
    except ImportError as e:  # the SFT data is only needed for x1w runs; never break other configs
        logging.getLogger(__name__).debug("x1w dataset reader unavailable (%s)", e)
        return
    x1w_data.install()


_install_x1w_dataset()


@dataclasses.dataclass(frozen=True)
class LeRobotX1wDataConfig(DataConfigFactory):
    """LeRobot columns of the real demonstrations (used for the SFT term) and env observations (used for RL)."""

    default_prompt: str | None = None
    output_action_dim: int = x1w_policy.ACTION_DIM

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/head": "head",
                        "observation/lower": "lower",
                        "observation/wrist": "wrist",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[x1w_policy.X1wInputs(model_type=model_config.model_type),
                    _transforms.DeltaActions(x1w_policy.DELTA_MASK)],
            outputs=[_transforms.AbsoluteActions(x1w_policy.DELTA_MASK),
                     x1w_policy.X1wOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory(default_prompt=self.default_prompt)(model_config),
            action_sequence_keys=("action",),
        )
