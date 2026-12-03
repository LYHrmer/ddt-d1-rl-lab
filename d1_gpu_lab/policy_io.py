"""Small shared I/O contracts for the D1 PPO checkpoint and deployment actor."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from mmap import PAGESIZE
import os
from pathlib import Path


SCHEMA = Path(__file__).with_name("contract.schema.json")
FORMAT = "d1_v2_rsl_ppo"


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


class _CheckpointWriter:
    """Write an ordinary PyTorch checkpoint with bounded dirty page cache."""

    BLOCK_BYTES = 1 << 20

    def __init__(self, stream):
        self.stream = stream
        self.released_bytes = 0

    def write(self, data):
        view = memoryview(data).cast("B")
        for offset in range(0, len(view), self.BLOCK_BYTES):
            self.stream.write(view[offset:offset+self.BLOCK_BYTES])
            if self.stream.tell()-self.released_bytes >= self.BLOCK_BYTES:
                self.flush()
        return len(view)

    def flush(self):
        self.stream.flush()
        fd = self.stream.fileno()
        os.fdatasync(fd)
        end = self.stream.tell()
        pages = end - end % PAGESIZE
        if pages > self.released_bytes:
            os.posix_fadvise(fd, self.released_bytes, pages-self.released_bytes, os.POSIX_FADV_DONTNEED)
            self.released_bytes = pages


def write_checkpoint(path: Path, state: dict):
    import torch

    with path.open("xb") as stream:
        torch.save(state, _CheckpointWriter(stream))


def actor_options():
    return {
        "hidden_dims": [256, 128, 64],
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

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    meta = saved["infos"]
    if meta["format"] != FORMAT or meta["contract_sha256"] != digest(SCHEMA):
        raise ValueError("checkpoint contract differs from the local v2 schema")
    width = actor_width(meta["enable_perception"])
    options = meta["actor_options"]
    current = actor_options()
    archived = {**current, "hidden_dims": [128, 64]}
    if width != meta["actor_width"] or options not in (current, archived):
        raise ValueError("checkpoint actor architecture differs from its declared deployment contract")
    inputs = TensorDict({"actor": torch.zeros(1, width)}, batch_size=[1])
    # RSL-RL consumes distribution_cfg["class_name"] during construction.
    model = MLPModel(inputs, {"actor": ["actor"]}, "actor", 16, **deepcopy(options))
    model.load_state_dict(saved["actor_state_dict"], strict=True)
    model.eval()
    return model, meta
