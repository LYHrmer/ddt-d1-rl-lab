"""Small shared I/O contracts for the D1 PPO checkpoint and deployment actor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


SCHEMA = Path(__file__).with_name("contract.schema.json")
FORMAT = "d1_v2_rsl_ppo"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def actor_options():
    return {
        "hidden_dims": [128, 64],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules:GaussianDistribution",
            "init_std": 0.40,
            "std_type": "log",
        },
    }


def checkpoint_actor(checkpoint: Path):
    """Restore just the actor from the official PPO state dict, including its mean and variance."""
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from d1_gpu_lab.contract import actor_width

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = saved["infos"]
    if meta["format"] != FORMAT or meta["contract_sha256"] != digest(SCHEMA):
        raise ValueError("checkpoint contract differs from the local v2 schema")
    width = actor_width(meta["enable_perception"])
    if width != meta["actor_width"] or meta["actor_options"] != actor_options():
        raise ValueError("checkpoint actor architecture differs from its declared deployment contract")
    inputs = TensorDict({"actor": torch.zeros(1, width)}, batch_size=[1])
    model = MLPModel(inputs, {"actor": ["actor"]}, "actor", 16, **actor_options())
    model.load_state_dict(saved["actor_state_dict"], strict=True)
    model.eval()
    return model, meta
