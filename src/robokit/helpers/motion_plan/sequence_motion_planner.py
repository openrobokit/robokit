# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
import dataclasses
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple, cast

import numpy as np
import warp as wp

from robokit.costs.composite_cost import CompositeCost
from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
from robokit.geom.covering_spheres import _compute_covering_spheres
from robokit.helpers.motion_plan.motion_plan_score_cost import MotionPlanScoreCost
from robokit.helpers.motion_plan.motion_planner_kernels import _blend_kernel
from robokit.helpers.motion_plan.segment_motion_planner import MotionPlanResult, SegmentMotionPlanner, WaypointLayout
from robokit.lie.se3 import se3_from_matrix, se3_to_matrix
from robokit.robo.robot_spec import JointType
from robokit.utils import warp_utils
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy.rotation_conversions import normalize_quaternion, quaternion_slerp
from robokit.xform.numpy.transforms import pose7_to_tf_mat, tf_mat_to_pose7


if TYPE_CHECKING:
    import torch

_LINE_STEP = 0.1  # m between the points a straight Cartesian line passes through


@dataclass
class AttachedObject:
    """A box (half extents `size`) or z-axis cylinder (radius, half height) carried by `link` at `T_link_object`.

    Attributes:
        link: The carrying link, rigid with a target link.
        collision_ignored_links: Links it may touch, besides `link`'s body and the bodies one joint from it.
    """

    link: str
    shape: Literal["box", "cylinder"]
    size: Tuple[float, ...]
    T_link_object: Optional[np.ndarray] = None
    collision_ignored_links: Tuple[str, ...] = ()


class _Timed(NamedTuple):
    """A segment on the plan's clock: its links, its start, end and hold's end (s), and its arrivals."""

    name: str
    links: List[int]
    start: float
    end: float
    until: float
    arrivals: List[Tuple[float, Any]]  # each pose it passes (a line's) or reaches: (time, poses or joints)


@dataclass
class Segment:
    """A move of `goal`'s links to it, then a hold; segments run in order, links it does not name free.

    Attributes:
        goal: Joints `(dofs,)`/`(batch, dofs)`, or target link names to poses `(7,)`/`(batch, 7)` (NumPy: or 4x4).
        name: Its name in the result's `segment_frames`; "" names it `segment <index>`.
        path: "free" for any path, "joints" for the straight joint-space line, "line" for straight Cartesian lines.
        hold: Seconds the robot then holds still at the goal while `joints` move.
        joints: Joint values (e.g. fingers) reached at the goal, or by the end of the hold.
        carry: An object its links carry on the way, checked against the world and the robot.
        rigid: Its links keep the relative poses they start the move in.
        duration: Seconds the move takes; None lets the planner time it.
        collide: False skips world collision while it moves (every link's).
    """

    goal: Any
    name: str = ""
    path: Literal["free", "joints", "line"] = "free"
    hold: float = 0.0
    joints: Dict[str, float] = field(default_factory=dict)
    carry: Optional[AttachedObject] = None
    rigid: bool = False
    duration: Optional[float] = None
    collide: bool = True


class SequenceMotionPlanner(SegmentMotionPlanner):
    """`SegmentMotionPlanner` through a list of `Segment`s, one after another."""

    def warmup(self, batch_size: int):
        """Fix the planner batch size and allocate its batch-shaped buffers, with those the attached objects use.

        Args:
            batch_size: Number of queries solved together.
        """
        first = self._batch_size is None
        super().warmup(batch_size)
        if not first:
            return
        mppi = self.config.stages[0].method == "mppi"
        optimizers = [self._trajectory_optimizer] if mppi else [*self._optimizers, *self._retry_optimizers.values()]
        # the self-collision checks of the stages and scores, whose attached radii and ignored pairs each solve sets
        stage_tasks = [t for o in optimizers for t in o._tasks if isinstance(t, TrajectorySelfCollisionCost)]
        scores = [s for o in optimizers for s in o._solver.score_terms if s is not None]
        scores = [t for s in scores for t in (s.terms if isinstance(s, CompositeCost) else [s])]
        scores = [t.self_collision_term for t in scores if isinstance(t, MotionPlanScoreCost)]
        tasks = list(dict.fromkeys([*stage_tasks, *(t for t in scores if t is not None)]))
        self._self_collision_tasks = tasks if self.config.max_attached_spheres else []
        self._pair_active = wp.ones(max([1, *(t.num_pairs for t in tasks)]), wp.int32, self.device)
        for task in self._self_collision_tasks:
            task.pair_mask = self._pair_active
            # the stages' checks also get the spheres each frame checks
            task.sphere_mask = self._sphere_active if task in stage_tasks else task.sphere_mask

    def _solve_waypoint_ik(
        self,
        waypoints: Sequence[wp.array],
        seed_q: Optional[wp.array],
        start_T_world_base: Optional[wp.array],
        scene_indices: wp.array,
        named: Sequence[int],
        spheres: Optional[np.ndarray] = None,
    ) -> Tuple[wp.array, list]:
        """Each waypoint's joints: a pose's best goal IK, started and resting at its neighbors' blend, else `seed_q`.

        Returns:
            The `(batch, waypoints, dofs)` joints, and each later pose's IK answers for every guess to pick from.
        """
        batch = waypoints[0].shape[0]
        joints: List[Optional[wp.array]] = [None if w.dtype == wp_vec7 else w for w in waypoints]
        picks = []
        for index, waypoint in enumerate(waypoints):
            if joints[index] is not None:
                continue
            # the nearest joints before and after, blended by their places in the list
            before = next((j for j in range(index - 1, -1, -1) if joints[j] is not None), None)
            after = next((j for j in range(index + 1, len(waypoints)) if joints[j] is not None), len(waypoints))
            reference = seed_q if before is None else joints[before]
            if after < len(waypoints) and (before is not None or seed_q is None):
                reference = joints[after]
                if before is not None:
                    reference = wp.empty_like(joints[before])
                    alpha = (index - before) / (after - before)
                    wp.launch(
                        _blend_kernel,
                        dim=reference.shape,
                        inputs=[joints[before], joints[after], alpha],
                        outputs=[reference],
                        device=self.device,
                    )
            rest = (
                None if reference is None else self.robot.state(q=wp.clone(reference), T_world_base=start_T_world_base)
            )
            target = waypoint.reshape((batch, len(self.target_link_indices)))
            if named[index] != -1 and rest is None:  # nothing to keep the links it leaves out at
                raise ValueError("A start pose naming some target links needs seed_q or a later joint waypoint.")
            if named[index] != -1:
                kept = (named[index] >> np.arange(len(self.target_link_indices)) & 1)[None, :, None] == 0
                T_world_link = self.robot.forward_kinematics(rest).T_world_link.numpy()[:, self.target_link_indices]
                target = wp.array(np.where(kept, T_world_link, target.numpy()), dtype=wp_vec7, device=self.device)
            if self._radii is not None and spheres is not None:  # the spheres both segments at the waypoint check
                held = spheres[index - 1] * spheres[min(index, len(spheres) - 1)]
                self._radii[0].assign(np.where(held != 0, self.robot.spec.collision_sphere_radii, -1.0e9))
            state = self.ik.solve(
                T_world_target=target,
                init_state=rest,
                rest_state=rest,
                scene_indices=scene_indices,
                T_world_base=None if self._floating else start_T_world_base,  # a fixed base stands on its mount
            )
            if index:  # every answer: each guess picks its own, blending with the pose goal past the list if no joints
                valid = (
                    cast(CompositeCost, self.ik._built[self._goal_score][0]).valid_count
                    if self._num_ik_goal_candidates_total > 1
                    else self._no_valid_count
                )
                valid = cast(wp.array, valid)[:batch]  # (a count shared with another batch may be longer)
                answers = (wp.clone(state.q), wp.clone(state.T_world_base), wp.clone(valid))
                picks.append((index, after, *answers))
            state = state if self.ik.num_solutions == 1 else state.gather(self._ik_best_indices)
            joints[index] = wp.clone(state.q)  # the solver reuses its buffers
        anchors = wp.empty((batch, len(joints), self.robot.num_actuated_joints), dtype=wp.float32, device=self.device)
        for index, q in enumerate(joints):
            wp.copy(anchors[:, index], q)
        if self._radii is not None:
            wp.copy(*self._radii)
        return anchors, picks

    def solve(
        self,
        start_q: wp.array,
        segments: Sequence[Segment],
        *,
        start_T_world_base: Optional[wp.array] = None,
        seed_q: Optional[wp.array] = None,
        scene_indices: Optional[wp.array] = None,
    ) -> MotionPlanResult[wp.array]:
        """Plan batched trajectories through `segments`, in order.

        Args:
            start_q: Start joints `(batch, dofs)`.
            segments: The moves, their goals Warp arrays: joints `(batch, dofs)` or link name to `wp_vec7` `(batch,)`.
            start_T_world_base: Base poses `wp_vec7` `(batch,)`: a floating base's start, or a fixed base's mount.
            seed_q: Optional IK seed: the goal IK's initialization, or the rest of a first pose before any joints.
            scene_indices: Optional scene index per batch row; defaults to zero.

        Returns:
            The plan, in buffers the next solve overwrites; the first fixes the batch.
        """
        if not segments:
            raise ValueError("A sequence needs a segment; use `planner.ik` for IK alone.")
        robot, device, dofs, spec = self.robot, self.device, self.robot.num_actuated_joints, self.robot.spec
        tools = self.target_link_indices
        names = [robot.link_names[i] for i in tools]
        queries = start_q.shape[0]
        mounted = start_T_world_base is not None  # a given base: a floating base's start, or a fixed base's mount
        if mounted and (start_T_world_base.dtype != wp_vec7 or start_T_world_base.shape != (queries,)):
            raise ValueError(
                f"start_T_world_base must be a ({queries},) wp_vec7 array, got {start_T_world_base.shape}."
            )
        if start_T_world_base is None:  # the identity, kept as an input so a captured solve reads it on replay
            identity = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], np.float32), (queries, 1))
            start_T_world_base = wp.array(identity, dtype=wp_vec7, device=device)
        goals = [s.goal for s in segments]
        batch = max(queries, self._batch_size or 0)
        if batch > queries:
            rows = wp.array(np.minimum(np.arange(batch), queries - 1), dtype=wp.int32, device=device)
            goals = [
                {k: warp_utils.gather(v, rows) for k, v in g.items()}
                if isinstance(g, dict)
                else warp_utils.gather(g, rows)
                for g in goals
            ]
            start_q = warp_utils.gather(start_q, rows)
            start_T_world_base, seed_q, scene_indices = (
                None if x is None else warp_utils.gather(x, rows) for x in (start_T_world_base, seed_q, scene_indices)
            )
        self.warmup(batch)
        scene_indices = scene_indices if scene_indices is not None else self._default_scene_indices

        joint_names = list(spec.actuated_joint_names)

        # --- schedule: each segment starts when the one before ends; its time a guess from the distance ---
        for s in segments:
            if isinstance(s.goal, dict) and (not s.goal or set(s.goal) - set(names)):
                raise ValueError(f"A segment's goal dict names target links among {names}, got {list(s.goal)}.")
        segment_names = [s.name or f"segment {index}" for index, s in enumerate(segments)]
        if len(set(segment_names)) < len(segment_names):  # names key their frames
            raise ValueError(f"Segments need distinct names, got {segment_names}.")
        links_of = [[names.index(k) for k in g] if isinstance(g, dict) else list(range(len(tools))) for g in goals]
        # lines need the links' poses
        guess = any(s.path == "line" for s in segments)

        def world_poses(q: wp.array) -> np.ndarray:  # the target links' poses `(batch, links, 7)`
            state = robot.forward_kinematics(robot.state(q=q, T_world_base=start_T_world_base))
            return state.T_world_link.numpy()[:, tools]

        pose = world_poses(start_q) if guess else np.zeros((batch, len(tools), 7), np.float32)  # as segments leave it
        clock, before = 0.0, {}  # before: each segment's starting poses
        plans: List[_Timed] = []
        for index, (s, goal, links) in enumerate(zip(segments, goals, links_of)):
            name = s.name or f"segment {index}"
            if isinstance(goal, dict):
                target = pose.copy()
                for k in links:
                    target[:, k] = cast(wp.array, goal[names[k]]).numpy()
            else:
                target = world_poses(cast(wp.array, goal)) if guess else pose
            if s.path == "line" and not isinstance(goal, dict):
                raise ValueError(f"Segment {name}'s straight Cartesian line needs pose goals.")
            if s.rigid and len(links) < 2:
                raise ValueError(f"Segment {name} is rigid: its goal names two links or more.")
            t0 = clock
            distance = float(np.linalg.norm(target[0, links, :3] - pose[0, links, :3], axis=-1).max())
            t1 = t0 + (s.duration if s.duration is not None else max(0.2, distance / 0.5))
            steps = max(1, int(np.ceil(distance / _LINE_STEP))) if s.path == "line" else 1
            arrivals = []
            for k in range(1, steps + 1):  # a line passes through poses on it, every `_LINE_STEP` or less
                at = target.copy()
                if k < steps:
                    at[:, links, :3] = pose[:, links, :3] + k / steps * (target[:, links, :3] - pose[:, links, :3])
                    at[:, links, 3:] = quaternion_slerp(pose[:, links, 3:], target[:, links, 3:], np.float32(k / steps))
                arrivals.append((t0 + k / steps * (t1 - t0), at if isinstance(goal, dict) or k < steps else goal))
            t2 = t1 + s.hold
            plans.append(_Timed(name, links, t0, t1, t2, arrivals))
            before[name] = pose.copy()
            pose = target.copy()
            clock = t2

        # --- waypoints: the start, then every time a segment starts or ends, with the links arriving there ---
        times = sorted(
            {0.0, *(t for p in plans for t in (p.start, p.end, p.until)), *(a[0] for p in plans for a in p.arrivals)}
        )
        at_time = {t: w for w, t in enumerate(times)}
        num_segments = len(times) - 1
        values: List[Any] = [start_q] + [None] * num_segments  # joints, or the poses of the links arriving there
        named = [-1] + [0] * num_segments
        for p in plans:
            held = [(p.until, p.arrivals[-1][1])] if p.until > p.end else []  # where its hold ends, still
            for w, value in [(at_time[t], v) for t, v in p.arrivals + held]:
                if not isinstance(value, np.ndarray):  # joints
                    values[w], named[w] = value, -1
                    continue
                values[w] = value.copy() if values[w] is None else values[w]
                values[w][:, p.links] = value[:, p.links]
                named[w] |= sum(1 << k for k in p.links)
        # the links a waypoint does not name stay where they are; one where moves only start names none
        values = [np.zeros((batch, len(tools), 7), np.float32) if v is None else v for v in values]
        named = [-1 if n == (1 << len(tools)) - 1 else n for n in named]
        waypoints = [v if isinstance(v, wp.array) else wp.array(v, dtype=wp_vec7, device=device) for v in values]

        # --- each segment between waypoints: what moves, holds, checks, durations, objects, relative poses ---
        locked, check_collision, durations = [0] * num_segments, [True] * num_segments, [None] * num_segments
        first_locked = [0] * num_segments  # the first stage's: lines free on the line term
        moving = np.zeros((num_segments, len(plans)), bool)  # each segment of the plan: the moves inside it
        for g in range(num_segments):
            timed = True  # a segment keeps its time where its move is not free
            for i, (p, s) in enumerate(zip(plans, segments)):
                if p.start <= times[g] < p.end:
                    moving[g, i], timed = True, s.duration is not None
                    bits = sum(1 << k for k in p.links)
                    locked[g] |= bits if s.path != "free" else 0
                    first_locked[g] |= bits if s.path == "joints" or (s.path == "line" and self._line is None) else 0
                    check_collision[g] &= s.collide
                elif p.end <= times[g] < p.until:  # a hold: still, for its time
                    locked[g] = first_locked[g] = (1 << len(tools)) - 1
            durations[g] = times[g + 1] - times[g] if timed else None
        locked = [-1 if b == (1 << len(tools)) - 1 else b for b in locked]
        first_locked = [-1 if b == (1 << len(tools)) - 1 else b for b in first_locked]
        fixed = np.array([d is not None for d in durations], dtype=bool)
        if self._line is not None:  # each segment's lines: where each of its links' line piece starts, and its way
            start = np.zeros((batch, num_segments, len(tools), 3), np.float32)
            axis = np.zeros((batch, num_segments, len(tools), 4), np.float32)
            for p, s in zip(plans, segments):
                if s.path != "line":
                    continue
                at = [(p.start, before[p.name]), *p.arrivals]
                for g in range(num_segments):
                    if not p.start <= times[g] < p.end:
                        continue
                    i = max(j for j in range(len(at) - 1) if at[j][0] <= times[g])
                    a, b = at[i][1][:, p.links, :3], at[i + 1][1][:, p.links, :3]
                    span = np.linalg.norm(b - a, axis=-1, keepdims=True)
                    start[:, g, p.links] = a
                    axis[:, g, p.links] = np.concatenate([(b - a) / np.maximum(span, 1e-9), span > 1e-6], -1)
            bufs = self._line_bufs.setdefault(
                num_segments,
                (
                    wp.zeros((batch, num_segments, len(tools)), dtype=wp.vec3, device=device),
                    wp.zeros((batch, num_segments, len(tools)), dtype=wp.vec4, device=device),
                ),
            )
            bufs[0].assign(start)
            bufs[1].assign(axis)
            self._line_segments = bufs
        goal_pose = waypoints[-1].dtype == wp_vec7 and named[-1] == -1  # its IK runs per guess, in the solve
        # holds and joint values set the waypoints' joints here, not by the solver's goal IK
        fill = any(s.hold > 0 or s.joints for s in segments)
        goal_pose = goal_pose and not fill

        # --- place attached objects and relative poses ---
        carried = {}  # each object, by its fields, and the plan's moves carrying it
        for p, s in enumerate(segments):
            if s.carry is not None:
                o = s.carry
                key = (
                    o.link,
                    o.shape,
                    tuple(o.size),
                    None if o.T_link_object is None else np.asarray(o.T_link_object).tobytes(),
                    tuple(o.collision_ignored_links),
                )
                carried.setdefault(key, (o, []))[1].append(p)
        pairs = list(dict.fromkeys((p.links[0], k) for p, s in zip(plans, segments) if s.rigid for k in p.links[1:]))
        slots, first = self.config.max_attached_spheres, self._num_robot_spheres
        if (carried and not slots) or len(pairs) > self.config.max_fixed_relative_poses:
            raise ValueError("Carried objects need max_attached_spheres; rigid segments max_fixed_relative_poses.")

        def body_of(link: int) -> int:  # the joint that moves it
            joint = int(spec.link_parent_joint_indices[link])
            while joint >= 0 and spec.joint_types[joint] == JointType.FIXED:
                joint = int(spec.parent_joint_indices[joint])
            return joint

        # each segment's checked spheres: the robot's own and those reserved for the objects it carries
        spheres = np.ones((num_segments, len(spec.collision_sphere_radii)), np.int32)
        if slots:
            spheres[:, first:] = 0
            # every sphere: the robot's own, then the slots, off (radius -1e9) but those its objects take
            centers, radii = spec.local_collision_sphere_centers.copy(), spec.collision_sphere_radii.copy()
            centers[first:], radii[first:] = 0.0, -1.0e9
            ignored = np.zeros((spheres.shape[1], spec.num_links), bool)  # each sphere's ignored links
            T_world_link = pose7_to_tf_mat(
                robot.forward_kinematics_numpy(np.zeros((1, dofs), np.float32), device=str(device))[0]
            )
            used = [0] * len(tools)
            for obj, carriers in carried.values():
                holder = robot.link_names.index(obj.link)
                # the object's spheres go on the target link its `link` is rigid with, in that link's frame
                k = next((k for k, t in enumerate(tools) if body_of(t) == body_of(holder)), None)
                if k is None:
                    raise ValueError(f"An attached object's link {obj.link} must be rigid with a target link.")
                T_link_object = np.eye(4) if obj.T_link_object is None else np.asarray(obj.T_link_object)
                T_target_object = np.linalg.inv(T_world_link[tools[k]]) @ T_world_link[holder] @ T_link_object
                cover = _compute_covering_spheres(obj.shape, obj.size, T_target_object)
                rows = first + k * slots + used[k] + np.arange(len(cover))
                used[k] += len(cover)
                if used[k] > slots:
                    raise ValueError(f"{names[k]} carries {used[k]} spheres, over max_attached_spheres={slots}.")
                centers[rows], radii[rows] = cover[:, :3], cover[:, 3]
                spheres[np.ix_(np.flatnonzero(moving[:, carriers].any(1)), rows)] = 1
                skip = [robot.link_names.index(x) for x in obj.collision_ignored_links]
                skip += [self._num_robot_links + tools.index(x) for x in skip if x in tools]  # and its spheres
                ignored[np.ix_(rows, skip)] = True
            # every copy of the spheres: the robot's (its links' bounds, on the device), goal IK's (the seeds' follow)
            radii = radii.astype(np.float32)
            spec.set_collision_spheres(centers, radii, str(device))
            cast(tuple, self._radii)[1].assign(radii)  # goal IK's copy
            for task in self._self_collision_tasks:  # (unfused, their graphs replay: each takes the spec's radii now)
                task._refresh_radii()
            link = spec.collision_spheres_link_indices
            for task in self._self_collision_tasks[:1]:  # all check the same pairs
                i, j = task._active_pairs_np.T
                self._pair_active[: len(i)].assign((~(ignored[i, link[j]] | ignored[j, link[i]])).astype(np.int32))
            self._evaluator = None  # built again with these spheres
        references = np.zeros((num_segments, self._reference_frames.shape[1]), np.int32)  # reference waypoint + 1
        if self._relative is not None:
            indices = [(tools[a], tools[b]) for a, b in pairs] + [(0, 0)] * (references.shape[1] - len(pairs))
            self._relative.link_pairs.assign(np.array(indices, np.int32))
            for p, s in enumerate(segments):
                for k in plans[p].links[1:] if s.rigid else ():
                    references[moving[:, p], pairs.index((plans[p].links[0], k))] = at_time[plans[p].start] + 1
        # each segment's checked spheres, relative pairs and named links
        segment_items = (spheres, references, named)

        # --- solve waypoint IK, leaving a pose goal to the solver's goal IK ---
        waypoint_q, picks = self._solve_waypoint_ik(
            waypoints[: num_segments + 1 - goal_pose], seed_q, start_T_world_base, scene_indices, named, spheres
        )
        if fill:  # each waypoint's joints: the joints moving links as solved, the others (fingers) as `joints` say
            anchors = waypoint_q.numpy()
            moves = spec.link_ancestor_joints_mask[tools].astype(int) @ (spec.joints_to_actuated_mapping != 0)
            arm = (moves > 0).any(0)
            for p, s in zip(plans, segments):
                taken = arm | (not isinstance(s.goal, dict))  # a joint goal sets every joint
                for t, _ in p.arrivals:
                    w = at_time[t]
                    anchors[:, w] = np.where(taken, anchors[:, w], anchors[:, w - 1])
                end = anchors[:, at_time[p.end]].copy()
                for joint, value in s.joints.items():
                    end[:, joint_names.index(joint)] = value
                anchors[:, at_time[p.until]] = end  # its joints set at the goal, or by the end of the hold
            waypoint_q.assign(anchors)
            picks = []  # each guess keeps these anchors

        # --- create split: frames per segment by duration, else evenly, resplit later by the time each needs ---
        steps = self.config.num_timesteps
        duration_frames = [None if d is None else max(1, round(d / self.config.dt)) for d in durations]
        spare_frames = steps - sum(c or 1 for c in duration_frames)
        if spare_frames < 0 or (spare_frames and all(fixed)):
            raise ValueError("Fixed durations and holds must fit num_timesteps frames, and fill them if all are fixed.")
        free = list(itertools.accumulate(int(c is None) for c in duration_frames))  # free segments so far
        min_frames = itertools.accumulate(c or 1 for c in duration_frames)  # frames so far before the spare frames
        frames = (0, *(b + round(spare_frames * k / (free[-1] or 1)) for b, k in zip(min_frames, free)))

        # --- solve ---
        if num_segments + 1 not in self._waypoint_bufs:  # each guess's waypoints
            rows = batch * self._trajectory_optimizer.num_candidates
            self._waypoint_bufs[num_segments + 1] = (
                wp.empty((rows, num_segments + 1, dofs), dtype=wp.float32, device=device),
                wp.empty((rows, num_segments + 1), dtype=wp_vec7, device=device),
            )
        known = [1, *(w.dtype == wp_vec7 for w in waypoints[1:-1]), 1]  # waypoints with a base pose
        # frames resplit by the time each part needs: the straight lines', then the first stage's paths'
        resplit = num_segments > 1 and self.config.resplit_waypoints and not fixed.all()

        def run(
            start_q: wp.array,
            base: wp.array,
            T_world_target: Optional[wp.array],
            target_q: Optional[wp.array],
            seed_q: Optional[wp.array],
            scene_indices: wp.array,
            waypoint_q: wp.array,
            rest_q: wp.array,
            *rest: Optional[wp.array],
        ):
            (
                answers,
                (new_frames, frames_wp, locked_wp, known_wp, fixed_wp, check_wp, first_wp, *items_wp, seconds_wp),
            ) = (
                rest[: len(answer_list)],
                rest[len(answer_list) :],
            )
            wp.copy(new_frames, frames_wp)  # the final frames start at the first split
            waypoint_layout = WaypointLayout(
                q=waypoint_q,
                frames=frames_wp,
                locked=locked_wp,
                known_base=known_wp,
                ik_picks=[(*p[:2], *answers[3 * k : 3 * k + 3]) for k, p in enumerate(picks)],
                check_collision=check_wp,
                lock_goal=int((not goal_pose and self.config.lock_goal) or locked[-1] != 0),
                resplit=(fixed_wp, new_frames) if resplit else None,
                segment_items=tuple(items_wp),
                first_locked=first_wp,
            )
            start_state = robot.state(q=start_q, T_world_base=base)
            self._plan(start_state, T_world_target, target_q, seed_q, rest_q, scene_indices, None, waypoint_layout)
            # each step its own time under the last retime, fixed segments keeping theirs
            self._retime(
                self._final_state.q, new_frames, seconds_wp, fixed_wp if fixed.any() else None, self._time_traj
            )

        head = (
            waypoint_q[:, 0],
            start_T_world_base,
            waypoints[-1] if goal_pose else None,
            None if goal_pose else waypoint_q[:, num_segments],
            seed_q if goal_pose else None,
            scene_indices,
            waypoint_q,
            waypoint_q[:, num_segments - 1],  # the goal IK's rest
        )
        # final frames, first split, locks, base poses, durations, checks, segment items: a replay holds them
        layout = [
            np.asarray(x, np.int32)
            for x in (frames, frames, locked, known, fixed, check_collision, first_locked, *segment_items)
        ]
        answer_list = tuple(answer for p in picks for answer in p[2:])
        fresh = len(head) + len(answer_list)  # the inputs a replay copies in; the layout is its key
        fixed_seconds = np.array([d or 0.0 for d in durations], np.float32)
        key = None
        if self.config.cuda_graph == "solve" and device.is_cuda and not fixed.any():
            key = (
                self._graph_revision,  # (moved spheres: the fused terms' args taken anew)
                tuple((x.shape, x.tobytes()) for x in layout),
                tuple(p[:2] for p in picks),
                tuple(None if x is None else x.shape for x in head + answer_list),
            )
        # a layout solved before is captured as one graph and replayed; a new one runs eagerly
        again, self._last_layout = key is not None and self.__dict__.get("_last_layout") == key, key
        if key is not None and (again or (self._solve_graph is not None and self._solve_graph[0] == key)):
            layout_wp = self._solve_graph[1][fresh:] if self._solve_graph and self._solve_graph[0] == key else None
            if layout_wp is None:
                held_for = wp.array(fixed_seconds, dtype=wp.float32, device=device)  # (no upload a replay)
                layout_wp = (*(wp.array(x, dtype=wp.int32, device=device) for x in layout), held_for)
            inputs = self._replay(key, (*head, *answer_list, *layout_wp), run, fresh)
        else:
            inputs = tuple(wp.clone(x) if k in (0, 3, 7) and x is not None else x for k, x in enumerate(head))
            inputs += answer_list + tuple(wp.array(x, dtype=wp.int32, device=device) for x in layout)
            inputs += (wp.array(fixed_seconds, dtype=wp.float32, device=device) if fixed.any() else self._no_seconds,)
            run(*inputs)
        new_frames = inputs[fresh]
        if resplit:
            frames = tuple(int(f) for f in new_frames.numpy())
        result: MotionPlanResult[wp.array] = MotionPlanResult(  # pyright: ignore[reportAssignmentType]  # slices
            q_traj=self._final_state.q[:queries],
            time_traj=self._time_traj[:queries],
            T_world_base_traj=self._final_state.T_world_base[:queries] if self._floating or mounted else None,
            waypoint_indices=frames,
            segment_frames={p.name: (frames[at_time[p.start]], frames[at_time[p.until]]) for p in plans},
        )
        return result

    def solve_numpy(
        self,
        start_q: np.ndarray,
        segments: Sequence[Segment],
        *,
        start_T_world_base: Optional[np.ndarray] = None,
        seed_q: Optional[np.ndarray] = None,
        scene_indices: Optional[np.ndarray] = None,
    ) -> MotionPlanResult[np.ndarray]:
        """NumPy wrapper for `solve` with 4x4 or 7D poses; unbatched values broadcast and results are copies."""
        device = self.device

        def joints(q: np.ndarray) -> np.ndarray:
            return np.atleast_2d(np.asarray(q, dtype=np.float32))

        def pose7(T: np.ndarray) -> np.ndarray:  # a 4x4 matrix or a 7-vector, batched or not
            T = np.asarray(T, np.float32)
            T = np.atleast_2d(tf_mat_to_pose7(T) if T.shape[-2:] == (4, 4) else T)
            return np.concatenate([T[:, :3], normalize_quaternion(T[:, 3:])], axis=-1)

        goals = [
            {k: pose7(v) for k, v in s.goal.items()} if isinstance(s.goal, dict) else joints(s.goal) for s in segments
        ]
        start_q, seed_q = joints(start_q), None if seed_q is None else joints(seed_q)
        base = None if start_T_world_base is None else np.atleast_2d(np.asarray(start_T_world_base, np.float32))
        scenes = None if scene_indices is None else np.atleast_1d(np.asarray(scene_indices, np.int32))
        arrays = [start_q, *(a for g in goals for a in (g.values() if isinstance(g, dict) else [g]))]
        batch = max(len(a) for a in [*arrays, *(x for x in (seed_q, base, scenes) if x is not None)])

        def array(value: np.ndarray, dtype=wp.float32) -> wp.array:  # an unbatched value broadcasts across queries
            return wp.from_numpy(np.broadcast_to(value, (batch, *value.shape[1:])).copy(), dtype=dtype, device=device)

        result = self.solve(
            array(start_q),
            [
                dataclasses.replace(
                    s, goal={k: array(v, wp_vec7) for k, v in g.items()} if isinstance(g, dict) else array(g)
                )
                for s, g in zip(segments, goals)
            ],
            start_T_world_base=None if base is None else array(base, wp_vec7),
            seed_q=None if seed_q is None else array(seed_q),
            scene_indices=None if scenes is None else array(scenes, wp.int32),
        )
        return MotionPlanResult(
            q_traj=cast(wp.array, result.q_traj).numpy().copy(),
            T_world_base_traj=None if result.T_world_base_traj is None else result.T_world_base_traj.numpy().copy(),
            time_traj=cast(wp.array, result.time_traj).numpy().copy(),
            waypoint_indices=result.waypoint_indices,
            segment_frames=result.segment_frames,
        )

    def solve_torch(
        self,
        start_q: "torch.Tensor",
        segments: Sequence[Segment],
        *,
        start_T_world_base: Optional["torch.Tensor"] = None,
        seed_q: Optional["torch.Tensor"] = None,
        scene_indices: Optional["torch.Tensor"] = None,
    ) -> MotionPlanResult["torch.Tensor"]:
        """Torch wrapper for `solve` with 4x4 pose matrices; plans without waypoint IK stay on device."""
        batched = [
            (x, 2)
            for x in (start_q, seed_q, *(s.goal for s in segments if not isinstance(s.goal, dict)))
            if x is not None
        ]
        batched += [(T, 3) for s in segments if isinstance(s.goal, dict) for T in s.goal.values()]
        batched += [(x, ndim) for x, ndim in ((start_T_world_base, 3), (scene_indices, 1)) if x is not None]
        batch = max((x.shape[0] for x, ndim in batched if x.ndim == ndim), default=1)

        def array(value: "torch.Tensor", dtype, ndim: int) -> wp.array:
            value = value[None] if value.ndim == ndim - 1 else value
            value = value.expand(batch, *value.shape[1:])  # an unbatched value broadcasts across queries
            if dtype is wp.mat44:
                return se3_from_matrix(wp.from_torch(value.contiguous(), dtype=wp.mat44))
            return wp.from_torch(value.contiguous(), dtype=dtype)

        result = self.solve(
            array(start_q, wp.float32, 2),
            [
                dataclasses.replace(
                    s,
                    goal={k: array(T, wp.mat44, 3) for k, T in s.goal.items()}
                    if isinstance(s.goal, dict)
                    else array(s.goal, wp.float32, 2),
                )
                for s in segments
            ],
            start_T_world_base=None if start_T_world_base is None else array(start_T_world_base, wp.mat44, 3),
            seed_q=None if seed_q is None else array(seed_q, wp.float32, 2),
            scene_indices=None if scene_indices is None else array(scene_indices.int(), wp.int32, 1),
        )
        return MotionPlanResult(
            q_traj=wp.to_torch(cast(wp.array, result.q_traj)).clone(),
            T_world_base_traj=None
            if result.T_world_base_traj is None
            else wp.to_torch(se3_to_matrix(cast(wp.array, result.T_world_base_traj))).clone(),
            time_traj=wp.to_torch(cast(wp.array, result.time_traj)).clone(),
            waypoint_indices=result.waypoint_indices,
            segment_frames=result.segment_frames,
        )
