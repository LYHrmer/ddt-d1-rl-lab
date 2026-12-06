"""Small shared I/O contracts for the D1 PPO checkpoint and deployment actor."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .contract_spec import ACTION_SCALE_PER_LEG, HARD_ACTION_SCALE_PER_LEG


SCHEMA = Path(__file__).with_name("contract.schema.json")
AME2_SCHEMA = Path(__file__).with_name("ame2_contract.schema.json")
FORMAT = "d1_v2_rsl_ppo"
AME2_FORMAT = "d1_v3_ame2_rsl_ppo"
LEGACY_AME2_SCHEMA_SHA256 = "48a7ca4d6fd5bdfc42255ed3839ed9ef91549aa1a5b2861f862dde57c65a8f9f"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, data: dict):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def write_checkpoint(path: Path, state: dict):
    import torch

    with path.open("xb") as stream:
        torch.save(state, stream)


def actor_options(perception="blind"):
    options = {
        "hidden_dims": [256, 128, 64],
        "activation": "elu",
        "obs_normalization": False,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules:GaussianDistribution",
            "init_std": 0.80,
            "std_type": "log",
        },
    }
    if perception == "ame2_map":
        options["cnn_cfg"] = {"actor_map": {"output_channels": [16, 32, 32], "kernel_size": 3,
                                            "stride": [1, 2, 2], "padding": 1, "activation": "elu"}}
    return options


def materialize_actor_options(options):
    """Provide CNNModel its public encoder override with explicit symmetric padding."""
    from torch import nn

    from .map_geometry import MAP_SHAPE

    resolved = deepcopy(options)
    config = resolved.pop("cnn_cfg", None)
    if config is None:
        return resolved
    cfg = config["actor_map"]
    channels, nx, ny = MAP_SHAPE
    kernel, padding = cfg["kernel_size"], cfg["padding"]
    layers = []
    for count, stride in zip(cfg["output_channels"], cfg["stride"]):
        layers.extend((nn.Conv2d(channels, count, kernel, stride=stride, padding=padding), nn.ELU()))
        nx, ny = ((side+2*padding-kernel)//stride+1 for side in (nx, ny))
        channels = count
    encoder = nn.Sequential(*layers, nn.Flatten(start_dim=1))
    encoder.output_channels = None
    encoder.output_dim = channels*nx*ny
    resolved["cnns"] = {"actor_map": encoder}
    return resolved


def deployment_schema(perception):
    return AME2_SCHEMA if perception == "ame2_map" else SCHEMA


def action_scale_from_metadata(scale=ACTION_SCALE_PER_LEG):
    scale = tuple(scale)
    if scale not in (ACTION_SCALE_PER_LEG, HARD_ACTION_SCALE_PER_LEG):
        raise ValueError("Unknown D1 action scale per leg")
    return scale


def valid_deployment_digest(perception, checksum, scale):
    if perception == "ame2_map" and checksum == LEGACY_AME2_SCHEMA_SHA256:
        return scale == ACTION_SCALE_PER_LEG
    return checksum == digest(deployment_schema(perception))


def actor_groups(perception):
    return ["actor", "actor_map"] if perception == "ame2_map" else ["actor"]


def actor_input_width(perception):
    from .contract_spec import BODY_WIDTH
    from .map_geometry import MAP_WIDTH

    return BODY_WIDTH + {"blind": 0, "perceptive": 8, "ame2_map": MAP_WIDTH}[perception]


def split_actor_input(flat, perception):
    from .contract_spec import BODY_WIDTH
    from .map_geometry import MAP_SHAPE

    if perception == "ame2_map":
        return {"actor": flat[:, :BODY_WIDTH], "actor_map": flat[:, BODY_WIDTH:].reshape(-1, *MAP_SHAPE)}
    return {"actor": flat}


def checkpoint_actor(checkpoint: Path):
    """Restore the actor with the observation preprocessing declared by its checkpoint."""
    import torch
    from rsl_rl.models import CNNModel, MLPModel
    from tensordict import TensorDict

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    meta = saved["infos"]
    mode = meta.get("perception", "perceptive" if meta["enable_perception"] else "blind")
    format_id = AME2_FORMAT if mode == "ame2_map" else FORMAT
    scale = action_scale_from_metadata(meta.get("action_scale_per_leg", ACTION_SCALE_PER_LEG))
    if meta["format"] != format_id or not valid_deployment_digest(mode, meta["contract_sha256"], scale):
        raise ValueError("checkpoint contract differs from the local deployment schema")
    width = actor_input_width(mode)
    options = meta["actor_options"]
    current = actor_options(mode)
    normalized = {**current, "obs_normalization": True}
    old_std = {**normalized, "distribution_cfg": {**normalized["distribution_cfg"], "init_std": 0.40}}
    old_widths = {**old_std, "hidden_dims": [128, 64]}
    supported = (current,) if mode == "ame2_map" else (current, normalized, old_std, old_widths)
    if width != meta["actor_width"] or options not in supported:
        raise ValueError("checkpoint actor architecture differs from its declared deployment contract")
    inputs = TensorDict(split_actor_input(torch.zeros(1, width), mode), batch_size=[1])
    # RSL-RL consumes distribution_cfg["class_name"] during construction.
    model_type = CNNModel if mode == "ame2_map" else MLPModel
    model = model_type(inputs, {"actor": actor_groups(mode)}, "actor", 16, **materialize_actor_options(options))
    model.load_state_dict(saved["actor_state_dict"], strict=True)
    model.eval()
    return model, meta
