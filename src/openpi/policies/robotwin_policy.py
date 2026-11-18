"""RoboTwin 2.0 (aloha-agilex, end-effector control) inputs/outputs.

State and actions are 16-D: per arm xyz (3) + quaternion (4, as reported by RoboTwin's endpose) + gripper (1),
left arm first. Actions are absolute end-effector targets (action[t] == state[t + 1] in the HumanGen data).
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

ACTION_DIM = 16
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def make_robotwin_example() -> dict:
    return {
        "state": np.zeros(ACTION_DIM, dtype=np.float32),
        "images": {cam: np.random.randint(256, size=(224, 224, 3), dtype=np.uint8) for cam in CAMERAS},
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RobotwinInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        images = {cam: _parse_image(data["images"][cam]) for cam in CAMERAS}
        inputs = {
            "state": np.asarray(data["state"], dtype=np.float32),
            "image": {
                "base_0_rgb": images["cam_high"],
                "left_wrist_0_rgb": images["cam_left_wrist"],
                "right_wrist_0_rgb": images["cam_right_wrist"],
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class RobotwinOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}
