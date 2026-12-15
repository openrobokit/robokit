"""Offline humanoid retargeting: whole clips stepped frame by frame, cut into windows solved at once."""

import copy
import itertools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.floor_cost import FloorCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting._kernels import (
    anchor_kernel,
    blend_windows_kernel,
    compute_targets_kernel,
    contact_kernel,
    init_windows_kernel,
    lift_kernel,
    pad_kernel,
    post_kernel,
    stitch_windows_kernel,
    store_step_kernel,
    target_inputs,
    to_own_root,
    window_rows_kernel,
)
from robokit.helpers.humanoid_retargeting.config import (
    HumanoidContext,
    HumanoidRetargeterOfflineConfig,
    _joint_centre,
    _resolve,
    _solve_robot,
)
from robokit.opt.optimizer import Context
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.robo.robot_spec import JointType
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import resolve_device, wp_device_type, wp_vec7
from robokit.xform.numpy import quaternion_apply


LIMBS: Tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "right_shoulder",
)
"""The human joints `compute_metrics_numpy` scores, by `HumanSkeleton.joints` part."""
SCORED = (2, 4, 5, 7, 9, 10)  # knees, elbows, wrists: ankles are left to the foot metrics (methods track ankle or toe)
SHANKS = (2, 3, 7, 8)  # knee, ankle per leg: the robot/human scale
ANKLES = (3, 8)
# each bone's two ends, `LIMBS` indices or 13 mid-hips, 14 mid-shoulders: trunk, upper arms, forearms, thighs, shins
BONES = ((13, 14), (11, 4), (12, 9), (4, 5), (9, 10), (1, 2), (6, 7), (2, 3), (7, 8))


class Tol:
    """Thresholds of the contact, skating, limit and failure metrics."""

    stance_height = 0.03  # a human ankle (scaled) is down within this of its clip's 5th-percentile height (m) ...
    stance_speed = 0.3  # ... and slower than this (m/s)
    skate_speed = 0.1  # a stance foot skates above this horizontal speed (m/s)
    limit = 1e-4  # a joint is outside a limit past this excess (rad or m)
    floor = 0.01  # a frame is through the floor (z = 0) when its lowest point is this deep (m)
    fail_bone = 60.0  # a frame fails when any bone points this far off the human's (deg)


def _bone_links(robot: Robot, links: Mapping[str, str]) -> Dict[str, Tuple[str, np.ndarray]]:
    """Each part's bone end, a link and a point in it: its joints' centre (hips, shoulders: above knees and elbows)."""
    spec, names = robot.spec, robot.spec.link_names
    joint = [int(j) for j in spec.link_parent_joint_indices]  # each link's joint (-1: the root's)
    chains, ends = {}, {}  # each part's joints from its link up to the root
    for part, link in links.items():
        j, chain = joint[names.index(link)], []
        while j != -1:
            chain, j = [*chain, j], int(spec.parent_joint_indices[j])
        chains[part] = [j for j in chain if spec.joint_types[j] != 0]  # moving
        body = names[joint.index(chains[part][0])] if chains[part] else link
        ends[part] = (link if body != link and body in links.values() else body, np.zeros(3))
    T = robot.forward_kinematics_numpy(
        np.zeros((1, spec.num_actuated_joints), np.float32), np.eye(1, 7, 3, dtype=np.float32), device="cpu"
    )[0].astype(np.float64)
    limbs = (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle"))
    for (side, other), (top, middle, bottom) in itertools.product((("left", "right"), ("right", "left")), limbs):
        mid, low = chains.get(f"{side}_{middle}"), chains.get(f"{side}_{bottom}", [])
        if mid and f"{other}_{middle}" in chains:
            limb = [j for j in mid if j not in chains[f"{other}_{middle}"]]  # up to the trunk
            first = joint.index(limb[-1])
            ends[f"{side}_{top}"] = (names[first], _joint_centre(robot, T, limb[1:], first))
        if mid and mid[0] in low:
            link = names.index(links[f"{side}_{bottom}"])
            ends[f"{side}_{bottom}"] = (names[link], _joint_centre(robot, T, low[: low.index(mid[0])], link))
        if f"{side}_{top}" in ends and f"{side}_{bottom}" in ends and mid:  # the hinge's point in line with the limb
            at = [
                T[names.index(ends[p][0]), :3] + quaternion_apply(T[names.index(ends[p][0]), 3:], ends[p][1])
                for p in (f"{side}_{top}", f"{side}_{bottom}")
            ]
            body = names.index(ends[f"{side}_{middle}"][0])
            ends[f"{side}_{middle}"] = (names[body], _joint_centre(robot, T, mid[:1], body, (at[0] + at[1]) / 2))
    return ends


class HumanoidRetargeterOffline:
    """Whole-clip retargeting, one step a frame over all clips' windows in one CUDA graph; `warmup`, then `solve`."""

    def __init__(
        self,
        config: HumanoidRetargeterOfflineConfig,
        robot: Optional[Robot] = None,
        device: Optional[wp_device_type] = None,
        scene: Optional[WarpScene] = None,
    ) -> None:
        self.robot = robot if robot is not None else config.load_robot()
        self.config = config = _resolve(config, self.robot)
        self._robot, self._root = _solve_robot(config, self.robot)  # outputs move back to `robot`'s own root
        self._root_state: Optional[RobotState] = None
        self._wp_device = resolve_device(device)
        self._scene = scene  # what a `HumanoidContext.SCENE` term collides with, e.g. the floor
        needs = set().union(*(term.needs() for term in config.terms if term.active))
        if HumanoidContext.SCENE in needs and scene is None:
            raise ValueError("a weighted scene collision term requires scene")
        self._hulls = config.hulls(self.robot) if HumanoidContext.HULLS in needs else None  # (the floor term's points)
        self._shape: Optional[Tuple[int, int]] = None
        self._key: Optional[Tuple[int, ...]] = None
        self._staging: Optional[Tuple[wp.array, wp.array, wp.array]] = None  # `solve_numpy`'s input and host buffers
        self._pool = ThreadPoolExecutor(8)  # `solve_numpy`'s host copies
        self._hulls_all: Optional[Dict[str, np.ndarray]] = None  # (`compute_metrics_numpy`'s, loaded once)

        self.human_joint_names = config.human_joint_names
        self._targets = config.target_arrays(self.human_joint_names)
        self._num_targets = len(self._targets.joint_indices)
        none = [wp.zeros(1, dtype=t, device=self._wp_device) for t in (wp.int32, wp.int32, wp.float32, wp.float32)]
        self._target_arrays_wp = [*target_inputs(self._targets, self._wp_device), *none]  # (no correspondence vectors)

    def warmup(self, batch_size: int, num_frames: int, valid_lengths: Optional[np.ndarray] = None):
        """Build and cache all state for padded `(batch_size, num_frames)` clips of `valid_lengths` (default: full)."""
        if batch_size < 1 or num_frames < 1:
            raise ValueError("batch_size and num_frames must be positive")
        if self._shape != (batch_size, num_frames):
            self._shape = (batch_size, num_frames)
            self._output_wp = wp.empty(
                (batch_size, num_frames, 7 + self.robot.spec.num_actuated_joints),
                dtype=wp.float32,  # type: ignore[reportArgumentType]
                device=self._wp_device,
            )
            self._default_human_heights_wp = wp.from_numpy(
                np.full(batch_size, self.config.human_height_assumption, dtype=np.float32),
                dtype=wp.float32,
                device=self._wp_device,
            )
        self._build(np.full(batch_size, num_frames) if valid_lengths is None else valid_lengths)

    def _build(self, lengths: np.ndarray):
        """Windows over each clip's first `lengths` frames, buffers, terms and captured steps."""
        assert self._shape is not None
        span = self._shape[1]  # (frames between clips)
        if self._robot is not self.robot:  # rerooted: its links are the robot's, so are its spheres
            spec = self.robot.spec
            self._robot.spec.set_collision_spheres(spec.local_collision_sphere_centers, spec.collision_sphere_radii)
        key = (span, self._robot.spec.sphere_revision, *(int(n) for n in lengths))  # (moved spheres: terms anew)
        if self._key == key:
            return
        self._key = None
        robot, config, dev = self._robot, self.config, self._wp_device
        assert config.foot_links is not None  # (`_resolve` lists them)
        dof, links = robot.spec.num_actuated_joints, list(config.link_mapping)
        lengths = np.asarray(lengths, dtype=np.int64)
        starts = np.arange(len(lengths), dtype=np.int64) * span
        frames = len(lengths) * span
        # a window per `window` frames of each clip (clip, first core frame), stepping from `context` frames before
        cores = np.array([(c, s) for c, n in enumerate(lengths) for s in range(0, n, config.window)], dtype=np.int64)
        c, s = cores[:, 0], cores[:, 1]
        s0, n = starts[c], lengths[c]
        first, end = s0 + np.maximum(0, s - config.context), s0 + np.minimum(s + config.window, n)
        W, L = len(cores), int((end - first).max())
        self._num_windows, self._num_steps = W, L
        self._win_start = wp.from_numpy(first.astype(np.int32), device=dev)
        self._win_core = wp.from_numpy((s0 + s).astype(np.int32), device=dev)
        self._win_len = wp.from_numpy((end - first).astype(np.int32), device=dev)
        self._clip_lo = wp.from_numpy(np.repeat(starts, span).astype(np.int32), device=dev)
        self._clip_hi = wp.from_numpy(np.repeat(starts + lengths, span).astype(np.int32), device=dev)

        # --- targets: every frame's; the terms read each window's current frame (`_rows`) ---
        self._T_world_target_wp = wp.zeros((frames, len(links)), dtype=wp_vec7, device=dev)
        self._T_world_overridden_wp = wp.zeros_like(self._T_world_target_wp)
        self._T_world_base_target_wp = wp.zeros(frames, dtype=wp_vec7, device=dev)
        self._unused_vectors_wp = wp.zeros((frames, 1, 3), dtype=wp.float32, device=dev)
        self._rows = wp.zeros(W, dtype=wp.int32, device=dev)

        # --- state, terms and the per-frame step ---
        state, prev = (
            robot.state(
                q=wp.zeros((W, dof), dtype=wp.float32, device=dev), T_world_base=wp.zeros(W, dtype=wp_vec7, device=dev)
            )
            for _ in range(2)
        )
        self._state, self._prev = state, prev
        self._var = VarValues({VarKey.ROBOT: state})
        velocity_limits = (
            np.array(config.velocity_limit_override, dtype=np.float32)
            if config.velocity_limit_override is not None
            else robot.spec.actuated_joint_velocity_limits.astype(np.float32)
        )
        self._tlink_wp = wp.array([robot.spec.link_names.index(n) for n in links], dtype=wp.int32, device=dev)
        ctx = HumanoidContext
        context: Dict[Context, Any] = {
            ctx.TARGET_LINKS: [robot.spec.link_names.index(name) for name in links],
            ctx.TARGETS: self._T_world_target_wp,
            ctx.OVERRIDDEN_TARGETS: self._T_world_overridden_wp,
            ctx.PREVIOUS_STATE: prev,
            ctx.VELOCITY_LIMITS: velocity_limits,
            ctx.STEP: config.velocity_limit_dt,
            ctx.SCENE: self._scene,
            ctx.HULLS: self._hulls,
        }
        # --- the feet: each one's last moving joint (thread), the target column it is down by, its floor term body ---
        spec = robot.spec
        moving = spec.link_parent_actuated_joint_indices  # each link's last moving joint: links fixed together share it
        foot = [int(moving[spec.link_names.index(n)]) for n in config.foot_links]
        fixed = {moving[spec.link_names.index(n)]: c for c, n in enumerate(links)}
        cols = [links.index(n) if n in links else fixed.get(t) for n, t in zip(config.foot_links, foot)]
        if None in cols:
            raise ValueError(f"foot_links: each with a target or fixed to a link with one: {cols}")
        F = max(len(cols), 1)
        self._foot_col_wp = wp.array(cols, dtype=wp.int32, device=dev)
        self._contact_wp = wp.zeros((frames, F), dtype=wp.int32, device=dev)
        self._anchor_wp = wp.zeros((W, F), dtype=wp.vec3, device=dev)
        self._lift_wp = wp.zeros(W, dtype=wp.float32, device=dev)  # (each window's targets' rise, the first solve's)
        self._contact = False  # (feet held while down: each foot has a floor term body)
        held = []
        self._tasks = []
        for template in config.terms:
            if template.active:
                task = copy.copy(template)  # (resolved here, the config's template stays as is)
                reads_targets = any(v is ctx.TARGETS or v is ctx.OVERRIDDEN_TARGETS for v in vars(task).values())
                if reads_targets and not isinstance(task, (PositionCost, RotationCost)):
                    raise ValueError(f"offline term {task.name!r}: only position and rotation terms read the targets")
                task.resolve(self._var, context)
                if reads_targets:
                    task.target_rows = self._rows  # each window's current frame
                if isinstance(task, FloorCost) and task.num_groups and cols:  # each body's foot, if below one
                    body_link = [int(task.link.numpy()[s]) for s in task.start.numpy()[: task.num_groups]]
                    below = spec.link_ancestor_joints_mask[body_link][:, spec.thread_joint_indices[foot]]
                    of = [int(b.argmax()) if b.any() else -1 for b in below]
                    if all(c in of for c in range(len(cols))):  # each foot held at its first body's joint
                        body = [of.index(c) for c in range(len(cols))]
                        thread = task.thread.numpy()[body]
                        held = [
                            list(spec.link_parent_joint_indices).index(spec.thread_joint_indices[t]) for t in thread
                        ]
                        task.contact, task.contact_rows, task.anchor = self._contact_wp, self._rows, self._anchor_wp
                        task.contact_of = wp.array(of, dtype=wp.int32, device=dev)
                        task.foot_link = wp.array(held, dtype=wp.int32, device=dev)
                        self._contact = True
                if task.active:
                    self._tasks.append(task)
        self._held_wp = wp.array(held or [0], dtype=wp.int32, device=dev)
        solver = replace(config.solver, cuda_graph_mode="none", early_stopping_interval=0)  # (all steps in one graph)
        cuda = wp.get_device(dev).is_cuda
        if cuda:  # LM's iterations fused
            solver = replace(solver, fused=solver.fused or "auto")  # (unfused where it can't)
        self._solvers = (solver, replace(solver, max_iter=config.frame_iters or solver.max_iter))  # start, frame
        self._optimizer = solver.build(self._tasks, dev) if self._tasks else None
        state.clamp_q_on_integrate = True  # joints stay within the limits
        limits = robot.spec.actuated_joint_limits.astype(np.float32)
        self._limits_wp = wp.from_numpy(limits, dtype=wp.float32, device=dev)
        self._q0_wp = wp.from_numpy(np.clip(spec.midrange_q, limits[:, 0], limits[:, 1]).astype(np.float32), device=dev)
        self._window_q = wp.zeros((L, W, dof), dtype=wp.float32, device=dev)
        self._window_base = wp.zeros((L, W), dtype=wp_vec7, device=dev)
        self._q_wp = wp.zeros((frames, dof), dtype=wp.float32, device=dev)
        self._base_wp = wp.zeros(frames, dtype=wp_vec7, device=dev)
        # --- the smoothing's taps ---
        tap = np.exp(-0.5 * (np.arange(int(np.ceil(3 * config.sigma)) + 1) / max(config.sigma, 1e-6)) ** 2)
        self._taps_wp = wp.array((tap / (tap[0] + 2 * tap[1:].sum())).astype(np.float32), device=dev)

        if self._optimizer is not None:
            self._optimizer.solve(self._var)  # allocate and compile before capture
        self._graph = None
        self._steps(1 if cuda else None)  # on CUDA: one step loads every kernel captured
        if cuda:
            wp.synchronize_device(dev)
            with wp.ScopedCapture(device=dev) as capture:
                self._steps()
            self._graph = capture.graph
        self._frames, self._span = frames, span
        self._key = key

    def _step(self, start: bool = False):
        wp.copy(self._prev.q, self._state.q)
        wp.copy(self._prev.T_world_base, self._state.T_world_base)
        self._prev.invalidate()
        self._state.invalidate()
        if self._optimizer is not None:
            self._optimizer.config = self._solvers[0 if start else 1]
            self._optimizer.solve(self._var)

    def _set_rows(self, step: int):
        wp.launch(
            window_rows_kernel,
            dim=self._num_windows,
            inputs=[self._win_start, self._win_len, step],
            outputs=[self._rows],
            device=self._wp_device,
        )

    def _steps(self, limit: Optional[int] = None):
        """Converge each window from the midrange onto its first frame, step through its frames, stitch."""
        state, dev = self._state, self._wp_device
        W, L, dof = (
            self._num_windows,
            min(self._num_steps, limit or self._num_steps),
            self.robot.spec.num_actuated_joints,
        )
        self._anchor_wp.zero_()  # (no foot held, no rise)
        self._lift_wp.zero_()
        lift = self._contact
        over = self._T_world_overridden_wp
        self._set_rows(0)
        wp.launch(
            init_windows_kernel,
            dim=(W, dof),
            inputs=[self._T_world_base_target_wp, self._win_start, self._q0_wp],
            outputs=[state.q, state.T_world_base],
            device=dev,
        )
        for _ in range(min(self.config.start_iters, limit or self.config.start_iters)):
            self._step(start=True)
        for t in range(L):
            self._set_rows(t)
            if lift:  # (the step's targets raised by the window's lift)
                wp.launch(
                    lift_kernel,
                    dim=(W, over.shape[1]),
                    inputs=[self._rows, self._lift_wp, 1.0],
                    outputs=[over],
                    device=dev,
                )
            self._step()
            if lift:
                wp.launch(
                    lift_kernel,
                    dim=(W, over.shape[1]),
                    inputs=[self._rows, self._lift_wp, -1.0],
                    outputs=[over],
                    device=dev,
                )
            if self._contact:  # where each foot is held next
                state.invalidate()
                wp.launch(
                    anchor_kernel,
                    dim=self._anchor_wp.shape,
                    inputs=[
                        self._robot.forward_kinematics(state).T_world_link,
                        self._held_wp,
                        self._rows,
                        self._contact_wp,
                        self._tlink_wp,
                        over,
                    ],
                    outputs=[self._anchor_wp, self._lift_wp],
                    device=dev,
                )
            wp.launch(
                store_step_kernel,
                dim=(W, dof),
                inputs=[state.q, state.T_world_base, t],
                outputs=[self._window_q, self._window_base],
                device=dev,
            )
        window = [self._window_q, self._window_base, self._win_start, self._win_core]
        wp.launch(
            stitch_windows_kernel,
            dim=(L, W),
            inputs=[*window, self._win_len],
            outputs=[self._q_wp, self._base_wp],
            device=dev,
        )
        wp.launch(
            blend_windows_kernel,
            dim=(self.config.context, W),
            inputs=window,
            outputs=[self._q_wp, self._base_wp],
            device=dev,
        )

    def _compute_targets(self, T_world_human: wp.array, human_heights: wp.array) -> wp.array:
        """Every frame's targets from `(batch, frames, joints)` human poses (a height each), or `(frames, joints)`."""
        stride = T_world_human.shape[1] if T_world_human.ndim == 3 else 1  # frames per height
        T_world_human = T_world_human.reshape((-1, len(self.human_joint_names)))
        wp.launch(
            compute_targets_kernel,
            dim=(self._frames, self._num_targets + 1),
            inputs=[
                T_world_human,
                human_heights,
                *self._target_arrays_wp,
                self._T_world_target_wp,
                self._T_world_base_target_wp,
                self._unused_vectors_wp,
                self._num_targets,
                0,
                self._targets.root_joint_index,
                self._targets.root_target_index,
                self._targets.root_scale,
                float(self.config.human_height_assumption),
                stride,
            ],
            device=self._wp_device,
        )
        wp.copy(self._T_world_overridden_wp, self._T_world_target_wp)
        if self._contact:  # when each foot is down
            wp.launch(
                contact_kernel,
                dim=(self._frames // self._span, self._foot_col_wp.shape[0]),
                inputs=[
                    self._T_world_target_wp,
                    self._clip_hi,
                    self._span,
                    self._foot_col_wp,
                    float(self.config.foot_height),
                    float(self.config.foot_speed * self.config.velocity_limit_dt),
                ],
                outputs=[self._contact_wp],
                device=self._wp_device,
            )
        return self._T_world_target_wp

    def _run(self, out: wp.array):
        """Solve, smooth, clamp and pack into `(frames, 7 + dofs)`."""
        dev = self._wp_device
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._steps()
        wp.launch(
            post_kernel,
            dim=self._frames,
            inputs=[self._q_wp, self._base_wp, self._clip_lo, self._clip_hi, self._taps_wp, self._limits_wp],
            outputs=[out, out[:, 7:]],
            device=dev,
        )
        if self._robot is not self.robot:
            self._root_state = to_own_root(self._robot, self._root, out, self._root_state)
        wp.launch(pad_kernel, dim=out.shape, inputs=[self._clip_hi], outputs=[out], device=dev)

    def solve(
        self,
        T_world_human: wp.array,
        valid_lengths: Optional[wp.array] = None,
        human_heights: Optional[wp.array] = None,
        *,
        out: Optional[wp.array] = None,
        target_overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> wp.array:
        """Retarget one padded `[B, T, J]` Warp trajectory batch of the shape `warmup` fixed.

        Args:
            T_world_human: Human joint transforms with shape `(batch, frames, joints)`.
            valid_lengths: Optional valid frame count for each padded batch element; new lengths rebuild.
            human_heights: Optional human height in meters for each batch element.
            out: Optional caller-owned output with shape `(batch, frames, 7 + dofs)`; padding repeats the last frame.
            target_overrides: Optional `(batch, frames, 7)` tracks per robot link that move `OVERRIDDEN_TARGETS`.

        Returns:
            `out` when provided; otherwise a reusable helper-owned buffer overwritten by the next call.
        """
        # --- validate inputs ---
        if self._shape is None:
            raise RuntimeError("call warmup() before solve()")
        batch, length = self._shape
        expected_shape = (batch, length, len(self.human_joint_names))
        if T_world_human.shape != expected_shape:
            raise ValueError(f"expected T_world_human shape {expected_shape}, got {T_world_human.shape}")
        heights = self._default_human_heights_wp if human_heights is None else human_heights
        if heights.shape != (batch,):
            raise ValueError(f"expected human_heights shape ({batch},), got {heights.shape}")
        lengths = np.full(batch, length) if valid_lengths is None else valid_lengths.numpy()
        if lengths.shape != (batch,) or not np.all((lengths >= 1) & (lengths <= length)):
            raise ValueError(f"valid_lengths must contain {batch} values in [1, {length}]")
        self._build(lengths)

        # --- targets, then the overrides ---
        self._compute_targets(T_world_human, heights)
        if target_overrides:
            names = list(self.config.link_mapping)
            targets = self._T_world_target_wp.numpy().reshape(batch, length, len(names), 7)
            for name, track in target_overrides.items():
                if name not in names:
                    raise ValueError(f"unknown target link: {name}")
                if track.shape != (batch, length, 7):
                    raise ValueError(f"expected override {name!r} shape {(batch, length, 7)}, got {track.shape}")
                targets[:, :, names.index(name)] = track
            self._T_world_overridden_wp.assign(targets.reshape(batch * length, len(names), 7))

        output = self._output_wp if out is None else out
        flat = output.reshape((batch * length, output.shape[-1]))
        self._run(flat)
        return output

    def solve_numpy(
        self,
        T_world_human: np.ndarray,
        valid_lengths: Optional[np.ndarray] = None,
        human_heights: Optional[np.ndarray] = None,
        *,
        target_overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Solve padded `[B, T, J, 7]` NumPy clips into a new array, moving valid frames a clip at a time (pinned)."""
        motions = np.asarray(T_world_human)
        if motions.ndim != 4 or motions.shape[-1] != 7:
            raise ValueError("T_world_human must have shape [B, T, J, 7]")
        batch, length, joints, _ = motions.shape
        if joints != len(self.human_joint_names):
            raise ValueError(f"expected J={len(self.human_joint_names)}, got {joints}")
        lengths = (
            np.full(batch, length, dtype=np.int32)
            if valid_lengths is None
            else np.asarray(valid_lengths, dtype=np.int32)
        )
        heights = (
            np.full(batch, self.config.human_height_assumption, dtype=np.float32)
            if human_heights is None
            else np.asarray(human_heights, dtype=np.float32)
        )
        if heights.shape != (batch,) or np.any(heights <= 0):
            raise ValueError(f"human_heights must contain {batch} positive values")
        self.warmup(batch, length, lengths)
        dev, dofs = self._wp_device, self._output_wp.shape[-1]
        cuda = wp.get_device(dev).is_cuda
        if self._staging is None or self._staging[0].shape != (batch, length, joints):
            self._staging = (
                wp.zeros((batch, length, joints), dtype=wp_vec7, device=dev),
                wp.empty((batch, length, joints), dtype=wp_vec7, device="cpu", pinned=cuda),  # type: ignore[reportArgumentType]
                wp.empty((batch, length, dofs), dtype=wp.float32, device="cpu", pinned=cuda),  # type: ignore[reportArgumentType]
            )
        motions_wp, host_in, host_out = self._staging
        staged_in, staged_out = host_in.numpy(), host_out.numpy()
        copy_in = lambda b: np.copyto(staged_in[b, : lengths[b]], motions[b, : lengths[b]])
        for b, _ in enumerate(self._pool.map(copy_in, range(batch))):
            wp.copy(motions_wp, host_in, b * length * joints, b * length * joints, int(lengths[b]) * joints)
        output = self.solve(
            motions_wp,
            wp.from_numpy(lengths, dtype=wp.int32, device=dev),
            wp.from_numpy(heights, dtype=wp.float32, device=dev),
            target_overrides=target_overrides,
        )
        landed = []  # each clip's valid frames copied out, an event after each
        for b in range(batch):
            wp.copy(host_out, output, b * length * dofs, b * length * dofs, int(lengths[b]) * dofs)
            landed.append(wp.get_stream(dev).record_event() if cuda else None)
        result = np.empty((batch, length, dofs), dtype=np.float32)

        def copy_out(b: int):
            result[b, : lengths[b]] = staged_out[b, : lengths[b]]
            result[b, lengths[b] :] = staged_out[b, lengths[b] - 1]

        jobs = []
        for b, event in enumerate(landed):
            if event is not None:
                wp.synchronize_event(event)
            jobs.append(self._pool.submit(copy_out, b))
        for job in jobs:
            job.result()
        return result

    def compute_metrics_numpy(
        self,
        q: np.ndarray,
        T_world_human: np.ndarray,
        fps: float = 30.0,
        robot: Optional[Robot] = None,
        links: Optional[Mapping[str, str]] = None,
        hulls: Optional[Mapping[str, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Score one clip's solution against its human, all lower-is-better: fidelity, limits, smoothness and the feet.

        Args:
            q: Base pose and joints per frame, `(frames, 7 + dofs)`; any solver's output works, not just this one's.
            T_world_human: The human's joint poses per frame, `(frames, joints, 7)` in `human_joint_names` order.
            fps: The clip's frame rate.
            robot: The robot `q` moves, in its joint order; default this retargeter's.
            links: Its link per `LIMBS` part, scored at its joints' centres; default the config's; none: unscored.
            hulls: Points per link in its frame, `{link: (n, 3)}`; default this robot's mesh hulls, else floor unscored.

        Example:
            >>> from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx
            >>> retargeter = HumanoidRetargeterOffline(g1_smplx, device="cpu")
            >>> robot, names = retargeter.robot, retargeter.human_joint_names
            >>> q = np.tile(np.r_[0, 0, 0.8, 1, 0, 0, 0, np.zeros(robot.spec.num_actuated_joints)], (8, 1))
            >>> T = robot.forward_kinematics_numpy(
            ...     q[:, 7:].astype(np.float32), q[:, :7].astype(np.float32), device="cpu"
            ... )
            >>> human = np.zeros((8, len(names), 7))  # the robot as the human: its joints' centres
            >>> for part, (link, point) in _bone_links(robot, g1_smplx.links).items():
            ...     pose = T[:, robot.spec.link_names.index(link)]
            ...     human[:, names.index(g1_smplx.skeleton.joints[part])] = pose
            ...     human[:, names.index(g1_smplx.skeleton.joints[part]), :3] += quaternion_apply(pose[0, 3:], point)
            >>> scores = retargeter.compute_metrics_numpy(q, human)
            >>> scores["mpjpe_m"] < 1e-6, scores["bone_err_deg"] < 0.1, scores["limit_violation_ratio"]
            (True, True, 0.0)
        """
        if robot is None and hulls is None:
            if self._hulls_all is None:
                self._hulls_all = self.config.hulls(self.robot, points=0)
            hulls = self._hulls_all
        robot = self.robot if robot is None else robot
        links = self.config.links if links is None else links
        named = [links.get(name, "") for name in LIMBS]
        ends = _bone_links(robot, {part: link for part, link in links.items() if link})
        scored = [i for i in SCORED if named[i]]
        q = np.asarray(q, dtype=np.float64)
        n = min(len(q), len(T_world_human))
        joints, base = q[:n, 7:], q[:n, :7]
        cols = [self.human_joint_names.index(self.config.skeleton.joints[name]) for name in LIMBS]
        human = np.asarray(T_world_human[:n, cols, :3], np.float64)
        names = robot.spec.link_names
        index = [names.index(ends[name][0]) if name in ends else 0 for name in LIMBS]
        local = np.array([ends[name][1] if name in ends else np.zeros(3) for name in LIMBS])
        links_T = [  # every link's pose per frame, and at rest
            robot.forward_kinematics_numpy(j.astype(np.float32), b.astype(np.float32), device="cpu").astype(np.float64)
            for j, b in ((joints, base), (np.zeros((1, joints.shape[1])), np.eye(1, 7, 3)))
        ]
        robot_pts, rest = [  # each joint's centre per frame, and at rest
            T[:, index, :3] + quaternion_apply(T[:, index, 3:], np.broadcast_to(local, T[:, index, :3].shape))
            for T in links_T
        ]
        rest = rest[0]

        # --- fidelity: knee, elbow, wrist centres about their centroid vs the human's, scaled by robot/human shanks ---
        shanks = [
            float(np.linalg.norm(p[..., SHANKS[::2], :] - p[..., SHANKS[1::2], :], axis=-1).mean())
            for p in (rest, human)
        ]
        scale = shanks[0] / shanks[1]
        x, y = robot_pts[:, scored], human[:, scored] * scale
        mpjpe = np.linalg.norm(x - x.mean(1, keepdims=True) - (y - y.mean(1, keepdims=True)), axis=-1)
        wa_mpjpe = []  # one similarity fit per 100 frames: base height and drift count, root-translation scale doesn't
        for start in range(0, n, 100):
            x = robot_pts[start : start + 100, scored].reshape(-1, 3)
            y = human[start : start + 100, scored].reshape(-1, 3) * scale
            xc, yc = x - x.mean(0), y - y.mean(0)
            u, d, vt = np.linalg.svd(yc.T @ xc)
            sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
            aligned = (d * sign).sum() / (xc**2).sum() * xc @ (u @ np.diag(sign) @ vt).T + y.mean(0)
            wa_mpjpe.append(np.linalg.norm(aligned - y, axis=-1))
        wa_mpjpe = np.concatenate(wa_mpjpe)

        # --- pose: each bone's world direction vs the human's, no offset fitted (a held lean or shrug counts) ---
        end = [names.index(ends[name][0]) if name in ends else -1 for name in LIMBS]
        end += [-2 if min(end[1], end[6]) >= 0 else -1, -3 if min(end[11], end[12]) >= 0 else -1]  # the mid-points
        pts = [robot_pts, human]
        pts = [np.concatenate([p, (p[:, [1]] + p[:, [6]]) / 2, (p[:, [11]] + p[:, [12]]) / 2], 1) for p in pts]
        bones = np.array([(i, j) for i, j in BONES if -1 not in (end[i], end[j]) and end[i] != end[j]]).reshape(-1, 2)
        a, b = (p[:, bones[:, 1]] - p[:, bones[:, 0]] for p in pts)
        cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        bone_err = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))  # (frames, bones)

        # --- limits and smoothness ---
        lower, upper = np.asarray(robot.spec.actuated_joint_limits, dtype=np.float64).T
        exceed = np.maximum(0, lower - joints) + np.maximum(0, joints - upper)
        velocity = np.diff(joints, axis=0) * fps

        # --- feet while the human's are down: horizontal slide ---
        ankles_h = human[:, ANKLES] * scale
        z_h = ankles_h[..., 2] - np.percentile(ankles_h[..., 2].min(1), 5)
        speed_h = np.linalg.norm(np.diff(ankles_h[..., :2], axis=0), axis=-1) * fps
        down = (z_h < Tol.stance_height) & (np.concatenate([speed_h[:1], speed_h]) < Tol.stance_speed)
        ankles_r = robot_pts[:, ANKLES]
        skate = np.linalg.norm(np.diff(ankles_r[..., :2], axis=0), axis=-1) * fps
        stance = down[1:] & down[:-1]

        # --- floor: each frame's lowest hull point (the link's height plus the point on its rotation's last row) ---
        low = np.full(n, np.inf)
        feet = np.full((n, 2), np.inf)  # and each leg's below its knee: the foot's while it is down
        up, joint_of = robot.spec.parent_joint_indices, robot.spec.link_parent_joint_indices
        tops = [int(joint_of[index[k]]) if LIMBS[k] in ends else -2 for k in SHANKS[::2]]  # each knee link's own joint
        for side, j in enumerate(
            tops
        ):  # up to the first that moves: a knee mapped to a fixed marker link keeps its leg
            while j >= 0 and robot.spec.joint_types[j] == JointType.FIXED:
                j = tops[side] = int(up[j])
        for link, points in (hulls or {}).items():
            if link in names:
                chain, j = set(), int(joint_of[names.index(link)])
                while j >= 0:  # the joints above the link: it is below a knee link whose joint is among them
                    chain, j = chain | {j}, int(up[j])
                T = links_T[0][:, names.index(link)]
                w, x, y, z = T[:, 3:].T
                zrow = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)
                for i in range(0, n, 1024):  # (frames by points, a chunk at a time)
                    z = T[i : i + 1024, 2] + (zrow[i : i + 1024] @ np.asarray(points, np.float64).T).min(1)
                    low[i : i + 1024] = np.minimum(low[i : i + 1024], z)
                    for side in (side for side, top in enumerate(tops) if top in chain):
                        feet[i : i + 1024, side] = np.minimum(feet[i : i + 1024, side], z)
        gap = np.maximum(feet, 0.0)[
            down & np.isfinite(feet)
        ]  # each foot's height over the floor while the human's is down
        return {
            "mpjpe_m": float(mpjpe.mean()),
            "wa_mpjpe_m": float(wa_mpjpe.mean()),
            "bone_err_deg": float(bone_err.mean()) if bone_err.size else float("nan"),
            "fail_ratio": float(np.mean(bone_err.max(1) > Tol.fail_bone)) if bone_err.size else float("nan"),
            "limit_violation_ratio": float(np.mean(exceed > Tol.limit)),
            "limit_max_exceed_rad": float(exceed.max()),
            "foot_skate_mps": float(skate[stance].mean()) if stance.any() else 0.0,
            "skate_ratio": float(np.mean(skate[stance] > Tol.skate_speed)) if stance.any() else 0.0,
            "foot_float_m": float(gap.mean()) if gap.size else float("nan"),
            "joint_acc": float(np.abs(np.diff(joints, n=2, axis=0)).mean() * fps**2),
            "joint_jerk": float(np.abs(np.diff(joints, n=3, axis=0)).mean() * fps**3),
            "max_joint_vel": float(np.abs(velocity).max()),
            "nan_frames": float(np.sum(~np.all(np.isfinite(q), axis=1))),
            "floor_ratio": float(np.mean(low < -Tol.floor)) if hulls else float("nan"),
            "floor_depth_m": float(np.maximum(-low, 0.0).mean()) if hulls else float("nan"),
        }


__all__ = ["ANKLES", "BONES", "LIMBS", "SCORED", "SHANKS", "HumanoidRetargeterOffline", "Tol"]
