"""Left/right sagittal reflection for the D1 deployment observation and action."""
import torch
from tensordict import TensorDict

from .contract import _like
from .contract_spec import BODY_WIDTH, FRAME_SIZE, HISTORY


# Axes in the base frame come from the compiled vendor MJCF. Hip axes point
# forward on both sides, while thigh, calf and wheel axes point left on both.
JOINT_REFLECTION = (-1., 1., 1., 1.) * 4
AXIAL_REFLECTION = (-1., 1., -1.)
POLAR_REFLECTION = (1., -1., 1.)
TWIST_COMMAND_REFLECTION = (1., -1., -1.)


def mirror_joints(values):
    legs = values.unflatten(-1, (2, 2, 4)).flip(-2).flatten(-3)
    return legs * _like(JOINT_REFLECTION, values)


def mirror_actor(vector):
    frames = vector[..., :BODY_WIDTH].unflatten(-1, (1+HISTORY, FRAME_SIZE))
    gyro, gravity, command, position, velocity, action = frames.split((3, 3, 3, 16, 16, 16), dim=-1)
    mirror = torch.cat((gyro*_like(AXIAL_REFLECTION, frames), gravity*_like(POLAR_REFLECTION, frames),
                        command*_like(TWIST_COMMAND_REFLECTION, frames), mirror_joints(position),
                        mirror_joints(velocity), mirror_joints(action)), dim=-1).flatten(-2)
    if vector.shape[-1] > BODY_WIDTH:
        # The four-ray order is two pitches on the left and two on the right,
        # repeated for the validity flags.
        rays = vector[..., BODY_WIDTH:].unflatten(-1, (2, 2, 2)).flip(-2).flatten(-3)
        mirror = torch.cat((mirror, rays), dim=-1)
    return mirror


def mirror_map(grid):
    return torch.flip(grid, dims=[-1])


def mirror_batch(env, obs=None, actions=None):
    """RSL-RL extension callback. Only the actor's inputs enter this loss."""
    if obs is not None:
        values = {"actor": torch.cat((obs["actor"], mirror_actor(obs["actor"])), dim=0)}
        if "actor_map" in obs:
            values["actor_map"] = torch.cat((obs["actor_map"], mirror_map(obs["actor_map"])), dim=0)
        obs = TensorDict(values, batch_size=(2*obs.batch_size[0],))
    if actions is not None:
        actions = torch.cat((actions, mirror_joints(actions)), dim=0)
    return obs, actions
