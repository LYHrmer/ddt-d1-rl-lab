"""D1 v2 deployable sensor, action and actuation contract for batched Torch tensors."""
from functools import lru_cache
import json
from pathlib import Path

import torch


SCHEMA = json.loads(Path(__file__).with_name("contract.schema.json").read_text())["x-d1-contract"]
JOINT_NAMES = tuple(SCHEMA["joint_order"])
WHEEL_INDICES = tuple(SCHEMA["wheel_indices"])
LEG_INDICES = tuple(i for i in range(16) if i not in WHEEL_INDICES)
DEFAULT_Q = tuple(SCHEMA["default_joint_q_per_leg"] * 4)
KP = tuple(SCHEMA["kp_per_leg"] * 4)
KD = tuple(SCHEMA["kd_per_leg"] * 4)
TORQUE_LIMIT = tuple(SCHEMA["torque_limit_nm_per_leg"] * 4)
ACTION_SCALE = tuple(SCHEMA["action_scale_per_leg"] * 4)
FRAME_SIZE, HISTORY, ACTION_DIM = 57, 10, 16
POLICY_DT, SERVO_DT, PHYSICS_DT = .020, .004, .002
NOMINAL_BASE_MASS_KG = 22.6528


def actor_width(enable_perception=False):
    return FRAME_SIZE * (1 + HISTORY) + (8 if enable_perception else 0)


def critic_width(enable_perception=False):
    return actor_width(enable_perception) + 23


@lru_cache(maxsize=128)
def _vector(values, device, dtype):
    return torch.tensor(values, dtype=dtype, device=device)


def _like(values, source):
    return _vector(tuple(values), source.device, source.dtype)


def inverse_rotate(quat, vector):
    """Rotate a world vector into the IMU/body frame, using wxyz quaternions."""
    quat = torch.nn.functional.normalize(quat, dim=-1)
    xyz = quat[..., 1:4]
    product = torch.linalg.cross(xyz, vector.expand_as(xyz), dim=-1)
    return vector - 2 * quat[..., :1] * product + 2 * torch.linalg.cross(xyz, product, dim=-1)


def build_frame(gyro_body, quat_wxyz, command, joint_q, joint_dq, last_clipped_action, previous_filtered_gyro):
    """One deployable 57-float frame and the filter state for the next decision."""
    filtered = .97 * gyro_body + .03 * previous_filtered_gyro
    gravity = inverse_rotate(quat_wxyz, _like((0., 0., -1.), gyro_body))
    bounded = command.clamp(_like(SCHEMA["command_min"], command), _like(SCHEMA["command_max"], command))
    offsets = joint_q - _like(DEFAULT_Q, joint_q)
    offsets[..., list(WHEEL_INDICES)] = 0.
    return torch.cat((.25 * filtered, gravity, bounded * _like(SCHEMA["command_scale"], command),
                      offsets, .05 * joint_dq, last_clipped_action), dim=-1).float(), filtered


def range_features(ranges):
    """Convert a physical range packet to four body-relative heights and four valid bits."""
    import math
    rays = SCHEMA["rays"]
    sines = [math.sin(math.radians(angle)) for angle in rays["down_angles_from_forward_deg"]]
    valid = torch.isfinite(ranges) & (ranges >= 0) & (ranges < rays["max_range_m"])
    height = rays["nominal_sensor_to_flat_ground_m"] - ranges * _like(sines, ranges)
    return torch.where(valid, height, 0.), valid


class DeployIO:
    """A 50 Hz encoder with independent filter, history and sensor-delay state per robot."""

    def __init__(self, num_envs, device, enable_perception=False, perception_delay=2):
        if perception_delay < 1:
            raise ValueError("The perceptive deployment contract requires a positive ray latency")
        self.num_envs, self.enable_perception = num_envs, enable_perception
        self.filtered = torch.zeros(num_envs, 3, device=device)
        self.history = torch.zeros(num_envs, HISTORY, FRAME_SIZE, device=device)
        self.first = torch.ones(num_envs, device=device, dtype=torch.bool)
        self.packets = torch.zeros(num_envs, perception_delay, 8, device=device) if enable_perception else None

    def reset(self, ids):
        self.filtered[ids] = 0.
        self.history[ids] = 0.
        self.first[ids] = True
        if self.packets is not None:
            self.packets[ids] = 0.

    def observe(self, gyro_body, quat_wxyz, command, joint_q, joint_dq, last_clipped_action,
                ray_heights=None, ray_valid=None, *, ids=None):
        """Advance once per decision. The signature accepts only onboard sensor/command channels."""
        rows = slice(None) if ids is None else ids
        frame, updated = build_frame(gyro_body, quat_wxyz, command, joint_q, joint_dq,
                                     last_clipped_action, self.filtered[rows])
        self.filtered[rows] = updated.to(self.filtered.dtype)
        history = torch.where(self.first[rows, None, None], frame[:, None, :], self.history[rows])
        out = [frame, history.flatten(1)]
        self.history[rows] = torch.cat((history[:, 1:], frame[:, None, :]), dim=1)
        self.first[rows] = False
        if self.enable_perception:
            if ray_heights is None or ray_valid is None or ray_heights.shape != (len(frame), 4):
                raise ValueError("Perceptive mode requires four synchronized ray heights and valid flags")
            if ray_valid.shape != ray_heights.shape:
                raise ValueError("Ray heights and validity shape differ")
            valid = ray_valid.bool() & torch.isfinite(ray_heights)
            packet = torch.cat((torch.where(valid, ray_heights, 0.), valid.float()), dim=-1)
            queue = self.packets[rows]
            # Slices share the storage; assemble the result before writing the new queue.
            out.append(queue[:, 0].clone())
            self.packets[rows] = torch.cat((queue[:, 1:], packet.unsqueeze(1)), dim=1)
        return torch.cat(out, dim=-1)


class ActionFIFO:
    """Apply zero to two whole decisions of latency to clipped normalized motor commands."""

    def __init__(self, num_envs, device, default_delay=1):
        if default_delay not in (0, 1, 2):
            raise ValueError("supported action latency is zero, one or two policy ticks")
        self.default_delay = default_delay
        self.latency = torch.full((num_envs,), default_delay, dtype=torch.long, device=device)
        self.last_clipped = torch.zeros(num_envs, ACTION_DIM, device=device)
        self.two_ago = torch.zeros_like(self.last_clipped)

    def reset(self, ids, latency=None):
        if latency is not None:
            sampled = torch.as_tensor(latency, device=self.latency.device)
            torch._assert_async(((sampled == sampled.long()) & (sampled >= 0) & (sampled <= 2)).all(),
                                "invalid action delay")
            latency = sampled.long()
        self.last_clipped[ids] = 0.
        self.two_ago[ids] = 0.
        self.latency[ids] = self.default_delay if latency is None else latency

    def push(self, action):
        if action.shape != self.last_clipped.shape:
            raise ValueError("expected a batched D1 action with 16 motors")
        torch._assert_async(torch.isfinite(action).all(), "non-finite D1 policy action")
        clipped = action.float().clamp(-1., 1.)
        delay = self.latency[:, None]
        applied = torch.where(delay == 0, clipped, torch.where(delay == 1, self.last_clipped, self.two_ago))
        self.two_ago.copy_(self.last_clipped)
        self.last_clipped.copy_(clipped)
        return applied


def servo_torque(executed, joint_q, joint_dq, kp_scale=1., kd_scale=1.):
    """One 250 Hz update. A leg uses position PD; each wheel has a velocity servo."""
    if isinstance(kp_scale, torch.Tensor) and kp_scale.ndim == 1:
        kp_scale = kp_scale[:, None]
    if isinstance(kd_scale, torch.Tensor) and kd_scale.ndim == 1:
        kd_scale = kd_scale[:, None]
    scaled = executed * _like(ACTION_SCALE, joint_q)
    target_q = _like(DEFAULT_Q, joint_q) + scaled
    target_dq = scaled * _like((0., 0., 0., 1.) * 4, joint_dq)
    raw = kp_scale * _like(KP, joint_q) * (target_q-joint_q) + kd_scale * _like(KD, joint_dq) * (target_dq-joint_dq)
    limit = _like(TORQUE_LIMIT, joint_q)
    return raw.clamp(-limit, limit)


def critic_observation(actor, true_body_velocity, wheel_contact, wheel_clearance, friction, base_mass_kg,
                       com_offset, kp_scale, kd_scale, action_latency, local_ground_height):
    """Privileged input is packed only after construction of the deployment input."""
    scalars = torch.stack((friction, base_mass_kg / NOMINAL_BASE_MASS_KG), dim=-1)
    actuation = torch.stack((kp_scale, kd_scale, action_latency.float()*.5), dim=-1)
    return torch.cat((actor, true_body_velocity, wheel_contact.float(), wheel_clearance, scalars, com_offset,
                      actuation, local_ground_height), dim=-1)
