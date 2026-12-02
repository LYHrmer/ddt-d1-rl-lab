"""Per-decision reward contributions; each returned item is weighted and time integrated."""
import math

import torch

from d1_gpu_lab.contract import POLICY_DT, TORQUE_LIMIT


def reward_terms(cfg, command, body_velocity, gyro_body, xy, parking_anchor, base_height_agl, gravity_body,
                 joint_q, torque, issued, previous_issued, nonwheel):
    speed_error = (command[:, :2] - body_velocity[:, :2]).square().sum(dim=-1)
    parked = (command == 0.).all(dim=-1)
    knee_excess = (-1.5 - joint_q[:, 2::4]).clamp_min(0.)
    thigh_excess = (joint_q[:, 1::4] - .95).clamp_min(0.)
    loss_of_height = (cfg.nominal_base_height_m-base_height_agl).clamp_min(0.)
    leg_support = (knee_excess.square() + thigh_excess.square()).mean(dim=-1) + 4.*loss_of_height.square()
    yaw_error = (command[:, 2]-gyro_body[:, 2]).square()
    parts = dict(lin_tracking=torch.exp(-speed_error/.25), yaw_tracking=torch.exp(-yaw_error/.36),
                 parking_speed=parked*body_velocity[:, :2].square().sum(dim=-1),
                 parking_displacement=parked*(xy-parking_anchor).square().sum(dim=-1),
                 base_height=(base_height_agl-cfg.nominal_base_height_m).square(),
                 attitude=(gravity_body[:, 2]+1.).clamp_min(0.),
                 high_speed_leg_support=leg_support*(command[:, 0].abs()/1.5).clamp(0., 1.),
                 torque=(torque/torque.new_tensor(TORQUE_LIMIT)).square().mean(dim=-1),
                 action_rate=(issued-previous_issued).square().mean(dim=-1),
                 nonwheel_contact=nonwheel.float())
    return {k: v*(getattr(cfg, k)*POLICY_DT) for k, v in parts.items()}


def terminated(cfg, base_height_agl, gravity_body, nonwheel):
    fallen = (base_height_agl < cfg.minimum_base_height_m) | (gravity_body[:, 2] > -math.cos(cfg.maximum_tilt_rad))
    return fallen | (cfg.terminate_on_nonwheel & nonwheel)
