"""Batched D1 physics. All tensors and physics steps stay on one CUDA stream."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mujoco_warp._src.types import vec6

from .assets import (GROUND_OFFSETS, HALF_WIDTH, LANE_SPACING, RAY_DIRECTIONS, RAY_MAX, RAY_ORIGINS,
                     TerrainConfig, WHEEL_RADIUS, initial_qpos, make_model, model_ids)
from .contract import servo_torque


PENETRATION_WARNING_M = .012


@wp.kernel
def _sample_world(nacon: wp.array[int], nefc: wp.array[int], overflow: wp.array[int],
                  qpos: wp.array2d[float], qvel: wp.array2d[float], stats: wp.array[int],
                  flags: wp.array2d[int], distance: wp.array[float], clear_illegal: bool):
    env = wp.tid()
    if env == 0:
        wp.atomic_max(stats, 0, nacon[0])
    wp.atomic_max(stats, 1, nefc[env])
    if overflow[env] != 0:
        wp.atomic_or(stats, 2, overflow[env])
    for j in range(23):
        if not wp.isfinite(qpos[env, j]):
            wp.atomic_or(stats, 3, 1)
    for j in range(22):
        if not wp.isfinite(qvel[env, j]):
            wp.atomic_or(stats, 3, 1)
    for j in range(4):
        flags[env, j] = 0
    if clear_illegal:
        flags[env, 4] = 0
    distance[env] = 0.0


@wp.kernel
def _sample_contacts(nacon: wp.array[int], worlds: wp.array[int], geoms: wp.array[wp.vec2i],
                     efc: wp.array2d[int], dist: wp.array[float], labels: wp.array[int],
                     flags: wp.array2d[int], distance: wp.array[float],
                     worst: wp.array2d[float], stats: wp.array[int]):
    i = wp.tid()
    if i < nacon[0] and efc[i, 0] >= 0:
        signed = dist[i]
        finite = wp.isfinite(signed)
        if not finite:
            wp.atomic_or(stats, 3, 1)
        a, b = labels[geoms[i][0]], labels[geoms[i][1]]
        # -1 marks static terrain, 0..3 wheel cylinders, 4 other robot geoms.
        if (a == -1) != (b == -1):
            world = worlds[i]
            robot_geom = wp.max(a, b)
            wp.atomic_max(flags, world, robot_geom, 1)
            if finite:
                wp.atomic_min(distance, world, signed)
                # Column 0 covers wheels. Column 1 covers all other robot parts.
                wp.atomic_min(worst, world, int(robot_geom == 4), signed)


class GPUPhysics:
    """MJLab/MJWarp float32 simulation with native-coordinate force controls.

    Wheel flags describe active constraints from the most recently solved 2 ms
    interval. Non-wheel flags aggregate all substeps in the last step/advance.
    Ray origins and clearance probes use forward kinematics refreshed
    from the completed endpoint. The domain parameters and absolute terrain probes
    are training diagnostics; the actor-facing sensor returns only four ranges.
    """
    def __init__(self, num_envs, terrain="flat", device="cuda:0", *, seed=0, nconmax=48, njmax=160,
                 local_course=True, repair_road_contact=None):
        if num_envs < 1 or torch.device(device).type != "cuda":
            raise ValueError("GPUPhysics requires a positive world count and an NVIDIA CUDA device")
        self.num_envs, self.device = num_envs, str(device)
        self.wp_device = wp.get_device(self.device)
        # MJLab captures CUDA graphs and Warp must own the capture stream. CUDA's
        # legacy null stream has no Warp capture registration.
        self.stream = wp.Stream(self.wp_device)
        self.torch_stream = wp.stream_to_torch(self.stream)
        kind = getattr(terrain, "kind", terrain)
        self._nlanes = 11 if kind in ("mixed", "course") else 1
        self.local_course = self._nlanes > 1 and local_course
        upload_terrain = terrain
        if self.local_course:
            config = terrain if isinstance(terrain, TerrainConfig) else TerrainConfig("course", seed=seed)
            upload_terrain = replace(config, course_anchor=True)
        # This native object is the upload model, including MJWarp's extra CCD flag.
        self.cpu_model = make_model(upload_terrain, seed=seed, for_warp=True)
        self.ids = model_ids(self.cpu_model)
        surface = getattr(upload_terrain, "surface_model", TerrainConfig().surface_model)
        correct_boxes = surface == "panels" if repair_road_contact is None else repair_road_contact
        self._contact_corrections = None
        self.terrain = terrain
        if self.local_course:
            self._course_anchor = int(self.cpu_model.body_mocapid[self.cpu_model.body("course_frame").id])
        o = self.cpu_model.opt
        # MJLab defaults to pyramidal/implicitfast; explicitly transfer vendor elliptic/Euler properties.
        cfg = MujocoCfg(timestep=float(o.timestep), integrator="euler", impratio=float(o.impratio),
                        cone="elliptic", solver="newton", iterations=o.iterations, tolerance=o.tolerance,
                        ls_iterations=o.ls_iterations, ls_tolerance=o.ls_tolerance, ccd_iterations=o.ccd_iterations)
        with self._work_stream():
            self.sim = Simulation(num_envs, SimulationCfg(mujoco=cfg, nconmax=nconmax, njmax=njmax),
                                  model=self.cpu_model, device=self.device)
            if correct_boxes and len(self.ids.terrain_geoms) > 1:
                from .road_contact import install
                self._contact_corrections = install(self.sim, self.cpu_model, self.ids)
            self.model, self.data = self.sim.wp_model, self.sim.wp_data
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.ctrl = wp.to_torch(self.data.ctrl)
            self.applied_force = wp.to_torch(self.data.xfrc_applied)
            self._flags = wp.zeros((num_envs, 5), dtype=int, device=self.wp_device)
            self._distance = wp.zeros(num_envs, dtype=float, device=self.wp_device)
            self._stats = wp.zeros(4, dtype=int, device=self.wp_device)
            self._worst = wp.zeros((num_envs, 2), dtype=float, device=self.wp_device)
            labels = np.full(self.cpu_model.ngeom, 4, dtype=np.int32)
            labels[list(self.ids.terrain_geoms)] = -1
            labels[list(self.ids.wheel_geoms)] = np.arange(4)
            self._labels = wp.array(labels, dtype=int, device=self.wp_device)
            self._label_tensor = wp.to_torch(self._labels)
            self._ray_exclude = wp.full(4, value=-1, dtype=int, device=self.wp_device)
            self._ranges = wp.empty((num_envs, 4), dtype=float, device=self.wp_device)
            self._hits = wp.empty((num_envs, 4), dtype=int, device=self.wp_device)
            self._normals = wp.empty((num_envs, 4), dtype=wp.vec3, device=self.wp_device)
        self._wx = self._tensor(self.ids.wheel_geoms, dtype=torch.long)
        self._terrain_ids = self._tensor(self.ids.terrain_geoms, dtype=torch.long)
        self._range_mount = self._tensor(RAY_ORIGINS)
        self._range_dir = self._tensor(RAY_DIRECTIONS)
        self._ground_offsets = self._tensor(GROUND_OFFSETS)
        self._initial = self._tensor(np.stack([initial_qpos(self.cpu_model, lane)
                                               for lane in range(self._nlanes)]))
        self._fields_expanded = False
        self._kinematics_current = False
        self.reset(torch.arange(num_envs, device=self.device))

    def _tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    @contextmanager
    def _work_stream(self):
        """Order input writes and result consumers across the caller and simulator streams."""
        caller = torch.cuda.current_stream(self.device)
        shared = caller.cuda_stream == self.torch_stream.cuda_stream
        if not shared:
            self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.stream, sync_enter=False):
                yield
        finally:
            if not shared:
                caller.wait_stream(self.torch_stream)

    def _sample(self, clear_illegal=True):
        d, c = self.data, self.data.contact
        wp.launch(_sample_world, self.num_envs, inputs=[d.nacon, d.nefc, d.overflow, d.qpos, d.qvel,
                  self._stats, self._flags, self._distance, clear_illegal], device=self.wp_device)
        wp.launch(_sample_contacts, d.naconmax, inputs=[d.nacon, c.worldid, c.geom, c.efc_address, c.dist,
                  self._labels, self._flags, self._distance, self._worst, self._stats], device=self.wp_device)

    def reset(self, ids, qpos=None, qvel=None, lanes=None):
        ids = self._tensor(ids, dtype=torch.long).reshape(-1)
        if not len(ids):
            return
        if lanes is None:
            lane_ids = torch.zeros_like(ids)
        else:
            lane_ids = self._tensor(lanes, dtype=torch.long).expand(len(ids))
        with self._work_stream():
            self.sim.reset(ids)
            self.qpos[ids] = self._initial[lane_ids] if qpos is None else self._tensor(qpos)
            if self.local_course:
                # Same physical route in each independent simulator; centre its
                # active lane at Y=0 before handing FP32 poses to GJK/EPA.
                translate_y = -LANE_SPACING*lane_ids
                self.qpos[ids, 1] += translate_y
                wp.to_torch(self.data.mocap_pos)[ids, self._course_anchor, 1] = translate_y
            self.qvel[ids] = 0. if qvel is None else self._tensor(qvel)
            self.sim.forward()
            self._sample()
        self._kinematics_current = True

    def step(self, torque, substeps=2):
        """Hold one set of commanded motor torques for this many 2 ms integrations."""
        self._integrate(torque, substeps, clear_illegal=True)

    def _integrate(self, torque, substeps, clear_illegal):
        if substeps <= 0:
            raise ValueError("substeps must be positive")
        self.ctrl.copy_(torque)
        with self._work_stream():
            for j in range(substeps):
                self.sim.step()
                self._sample(clear_illegal and j == 0)
        self._kinematics_current = False

    def advance(self, action, kp_scale=None, kd_scale=None):
        """The outer control loop supplies the delayed/clipped 50 Hz action."""
        kp = 1. if kp_scale is None else kp_scale
        kd = 1. if kd_scale is None else kd_scale
        with self._work_stream():
            for servo in range(5):
                tau = servo_torque(action, self.qpos[:, 7:], self.qvel[:, 6:], kp, kd)
                self._integrate(tau, 2, clear_illegal=servo == 0)

    def contacts(self):
        flags = wp.to_torch(self._flags).bool()
        return flags[:, :4], flags[:, 4], wp.to_torch(self._distance)

    def reset_diagnostics(self):
        """Start a rollout's measurements without changing any world state."""
        with self._work_stream():
            self._worst.zero_()
            self._stats.zero_()
            if self._contact_corrections is not None:
                self._contact_corrections.zero_()

    def diagnostics(self):
        with self._work_stream():
            contacts, constraints, bits, invalid = (int(v) for v in self._stats.numpy())
            wheel, nonwheel = self._worst.numpy().T
        wheel_warning = wheel < -PENETRATION_WARNING_M
        nonwheel_warning = nonwheel < -PENETRATION_WARNING_M
        min_wheel, min_nonwheel = float(wheel.min()), float(nonwheel.min())
        return dict(ncon_peak=contacts, ncon_capacity=self.data.naconmax,
                    nj_peak=constraints, nj_capacity=self.data.njmax, overflow_bits=bits,
                    overflow=bool(bits or contacts > self.data.naconmax or constraints > self.data.njmax),
                    road_geometry_repairs=int(self._contact_corrections.numpy()[0]) if self._contact_corrections is not None else 0,
                    min_contact_dist_m=min(min_wheel, min_nonwheel), min_wheel_contact_dist_m=min_wheel,
                    min_nonwheel_contact_dist_m=min_nonwheel, penetration_warning_m=PENETRATION_WARNING_M,
                    penetration_warning_envs=int(np.count_nonzero(wheel_warning | nonwheel_warning)),
                    wheel_penetration_warning_envs=int(np.count_nonzero(wheel_warning)),
                    nonwheel_penetration_warning_envs=int(np.count_nonzero(nonwheel_warning)),
                    nonfinite=bool(invalid))

    def _refresh_pose(self):
        if not self._kinematics_current:
            with self._work_stream():
                mjw.kinematics(self.model, self.data)
            self._kinematics_current = True

    def _points(self, offsets):
        self._refresh_pose()
        base = self.ids.base_body
        rotation = wp.to_torch(self.data.xmat)[:, base].transpose(1, 2)
        base_pos = wp.to_torch(self.data.xpos)[:, base, None]
        return base_pos + offsets @ rotation, rotation

    def _cast(self, origins, directions, include_robot):
        origins, directions = origins.contiguous(), directions.contiguous()
        with self._work_stream():
            mjw.rays(self.model, self.data, wp.from_torch(origins, dtype=wp.vec3),
                     wp.from_torch(directions, dtype=wp.vec3), vec6(1,0,0,int(include_robot),0,0),
                     True, self._ray_exclude, self._ranges, self._hits, self._normals)
        return wp.to_torch(self._ranges), wp.to_torch(self._hits)

    def rays(self):
        origins, rotation = self._points(self._range_mount)
        dist, hits = self._cast(origins, self._range_dir @ rotation, include_robot=True)
        correct = (hits >= 0) & (self._label_tensor[hits.long().clamp_min(0)] == -1)
        return torch.where(correct & (dist >= 0) & (dist < RAY_MAX), dist, RAY_MAX)

    def _ground(self, xy):
        origins = torch.cat((xy, torch.full_like(xy[..., :1], 3.)), dim=2)
        direction = torch.zeros_like(origins)
        direction[..., 2] = -1.
        dist, _ = self._cast(origins, direction, include_robot=False)
        return torch.where(dist >= 0, 3.-dist, torch.nan)

    def wheel_clearance(self):
        self._refresh_pose()
        center = wp.to_torch(self.data.geom_xpos)[:, self._wx]
        axis_z = wp.to_torch(self.data.geom_xmat)[:, self._wx, 2, 2]
        extent = WHEEL_RADIUS * torch.sqrt((1.-axis_z.square()).clamp_min(0.)) + HALF_WIDTH * axis_z.abs()
        return center[..., 2] - extent - self._ground(center[..., :2])

    def ground_samples(self):
        points, _ = self._points(self._ground_offsets)
        return self._ground(points[..., :2])

    def randomize(self, ids, friction, mass_scale, com_offset):
        """Set terrain friction, base mass/inertia scale and body-local COM shift in physical units."""
        ids = self._tensor(ids, dtype=torch.long).reshape(-1)
        if not len(ids):
            return
        base = self.ids.base_body
        with self._work_stream():
            if not self._fields_expanded:
                self.sim.expand_model_fields(("geom_friction", "body_mass", "body_inertia", "body_ipos",
                                              "body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0"))
                self._fields_expanded = True
            fric = wp.to_torch(self.model.geom_friction)
            fric[ids[:, None], self._terrain_ids, 0] = self._tensor(friction).reshape(-1, 1)
            scale = self._tensor(mass_scale).reshape(-1)
            wp.to_torch(self.model.body_mass)[ids, base] = self.cpu_model.body_mass[base]*scale
            wp.to_torch(self.model.body_inertia)[ids, base] = self._tensor(self.cpu_model.body_inertia[base])*scale[:, None]
            wp.to_torch(self.model.body_ipos)[ids, base] = self._tensor(self.cpu_model.body_ipos[base])+self._tensor(com_offset)
            self.sim.recompute_constants(RecomputeLevel.set_const)
        self._kinematics_current = False

    def push(self, ids, forces_xyz):
        """Persistent world-frame force in newtons at the base COM. Pass zero to release."""
        ids = self._tensor(ids, dtype=torch.long).reshape(-1)
        self.applied_force[ids, self.ids.base_body, :3] = self._tensor(forces_xyz)
