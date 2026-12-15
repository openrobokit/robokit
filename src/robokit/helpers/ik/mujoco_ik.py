"""MujocoIK: robokit's IK on a robot's URDF for the same robot inside a MuJoCo model, posed in the model's world."""

from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from robokit.helpers.ik.config import IKSolverConfig
from robokit.helpers.ik.ik import IKSolver
from robokit.robo.robot import Robot
from robokit.sim import build_sim
from robokit.xform.numpy import pose7_to_tf_mat, tf_mat_to_pose7


if TYPE_CHECKING:
    import mujoco  # pyright: ignore[reportMissingImports]


class MujocoIK:
    """Solve `config` on `robot` for its joints in `model`, which holds the robot where its world puts it.

    Args:
        config: The IK, e.g. `presets.single_candidate`; a solver is built per target links and batch size.
        robot: The robot's URDF model; its actuated joints are joints of `model`, named as `joints` maps them.
        model: The `mujoco.MjModel` holding the robot.
        link: A link of both, whose pose at the model's `qpos0` places the robot's base in the model's world.
        joints: `{robot joint: model joint}` where their names differ.
        moving: The robot joints the IK moves; None: all of them.
        device: The IK's device; a few small solves run fastest on the CPU.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco)
        >>> import mujoco
        >>> from robokit.helpers.ik import presets
        >>> urdf = '''<robot name="arm"><link name="base"/><link name="a"/><link name="b"/>
        ...   <joint name="j1" type="revolute"><parent link="base"/><child link="a"/><axis xyz="0 0 1"/>
        ...     <limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
        ...   <joint name="j2" type="revolute"><parent link="a"/><child link="b"/><origin xyz="0.5 0 0"/>
        ...     <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint></robot>'''
        >>> mjcf = '''<mujoco><compiler angle="radian"/><worldbody><body name="base" pos="0 1 0"><body name="a">
        ...   <joint name="arm_j1" axis="0 0 1" range="-3 3"/><geom size="0.05"/>
        ...   <body name="b" pos="0.5 0 0"><joint name="arm_j2" axis="0 0 1" range="-3 3"/><geom size="0.05"/>
        ...   </body></body></body></worldbody></mujoco>'''
        >>> model = mujoco.MjModel.from_xml_string(mjcf)
        >>> joints = {"j1": "arm_j1", "j2": "arm_j2"}
        >>> ik = MujocoIK(presets.single_candidate, Robot.load(urdf), model, "base", joints, device="cpu")
        >>> T = np.eye(4)
        >>> T[:3, 3] = [0.0, 1.5, 0.0]  # link b 0.5 m along the base's y, unturned: j1 at 90 degrees, j2 at -90
        >>> qpos = ik.solve(np.full((1, 2), 0.1), ["b"], T[None, None])
        >>> np.round(qpos, 2).tolist()
        [[1.57, -1.57]]
    """

    def __init__(
        self,
        config: IKSolverConfig,
        robot: Robot,
        model: "mujoco.MjModel",
        link: str,
        joints: Optional[Mapping[str, str]] = None,
        moving: Optional[Sequence[str]] = None,
        device: str = "cpu",
    ):
        self.config, self.robot, self.device = config, robot, device
        names = [(joints or {}).get(n, n) for n in robot.spec.actuated_joint_names]
        self.qpos_adr = np.array([model.joint(n).qposadr[0] for n in names])
        self.limits = model.jnt_range[[model.joint(n).id for n in names]]
        self.mask = [float(moving is None or n in moving) for n in robot.spec.actuated_joint_names]
        sim = build_sim(model, "mujoco", 1, cpu_state=True)  # the model's poses at `qpos0`
        T_world_link = np.eye(4)
        T_world_link[:3, :3], T_world_link[:3, 3] = (
            sim.data.xmat.numpy()[0, model.body(link).id],
            sim.data.xpos.numpy()[0, model.body(link).id],
        )
        q0 = model.qpos0[self.qpos_adr].astype(np.float32)[None]
        T_base_link = pose7_to_tf_mat(
            robot.forward_kinematics_numpy(q0, device=device)[0, robot.link_names.index(link)]
        )
        self.T_world_base = tf_mat_to_pose7(T_world_link @ np.linalg.inv(T_base_link))
        self._solvers: Dict[Tuple[Tuple[str, ...], int], IKSolver] = {}

    def solve(self, qpos: Any, links: Sequence[str], T_world_target: np.ndarray, smooth: bool = False) -> np.ndarray:
        """Each row of `qpos` `(batch, nq)` with the robot's joints moved, from there, to put `links` at the targets.

        Args:
            qpos: The model's joint positions, one start per row.
            links: The robot links the targets are for.
            T_world_target: Their poses in the model's world, `(batch or 1, len(links), 4, 4)`.
            smooth: Also start from each row's joints as `IKContext.PREVIOUS_STATE`, for a config's smoothness term.

        Returns:
            `qpos` with the robot's joints solved, within the model's joint ranges.
        """
        qpos = np.array(qpos, dtype=float, ndmin=2)
        key = (tuple(links), len(qpos))  # a solver per target links and batch size
        if key not in self._solvers:
            self._solvers[key] = IKSolver(self.config, robot=self.robot, target_links=list(links), device=self.device)
            self._solvers[key].set_active_joint_mask(self.mask)
        q = qpos[:, self.qpos_adr].astype(np.float32)
        targets = np.broadcast_to(T_world_target, (len(qpos), *np.shape(T_world_target)[1:]))
        state = self._solvers[key].solve_numpy(
            targets, init_state=q, prev_state=q if smooth else None, T_world_base=self.T_world_base
        )
        qpos[:, self.qpos_adr] = np.clip(state.q.numpy(), *self.limits.T)
        return qpos


__all__ = ["MujocoIK"]
