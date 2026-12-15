import numpy as np
import pytest
import warp as wp

from robokit.robo.robot_kernels import MAX_DYNAMICS_JOINTS, rnea_func
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.warp_utils import wp_vec7


# a two-link planar arm about y: point masses m1, m2 at l1, l2 along each link's x, the second link fixed to a tip
TWO_LINK_URDF = """<robot name="arm">
<link name="base"/>
<link name="a"><inertial><origin xyz="{l1} 0 0"/><mass value="{m1}"/>
<inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial></link>
<link name="b"/>
<link name="tip"><inertial><origin xyz="{l2} 0 0"/><mass value="{m2}"/>
<inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial></link>
<joint name="j1" type="revolute"><parent link="base"/><child link="a"/><axis xyz="0 1 0"/>
<limit lower="-3" upper="3" effort="10" velocity="1"/></joint>
<joint name="j2" type="revolute"><parent link="a"/><child link="b"/><origin xyz="{l1} 0 0"/><axis xyz="0 1 0"/>
<limit lower="-3" upper="3" effort="5" velocity="1"/>{mimic}</joint>
<joint name="fixed_tip" type="fixed"><parent link="b"/><child link="tip"/></joint>
</robot>"""

# hinge, slide and offset hinge, rotated inertias, a fixed tip body; efforts from a joint range and a geared motor
_MJCF = """<mujoco model="rnea_arm">
  <worldbody>
    <body name="base">
      <body name="l1" pos="0 0 0.1" euler="0.2 0 0">
        <joint name="j1" type="hinge" axis="0 0 1" actuatorfrcrange="-5 5"/>
        <inertial pos="0.02 0.01 0.05" quat="0.9 0.1 0.2 0.3" mass="1.2" diaginertia="0.01 0.02 0.015"/>
        <body name="l2" pos="0 0.03 0.1" euler="0 0.3 0">
          <joint name="j2" type="slide" axis="1 0 0"/>
          <inertial pos="0 0 0.03" mass="0.8" diaginertia="0.004 0.005 0.006"/>
          <body name="l3" pos="0 0 0.08">
            <joint name="j3" type="hinge" axis="0 1 0" pos="0.02 0 0"/>
            <inertial pos="0.01 0 0.04" quat="0.7 0 0.7 0.1" mass="0.5" diaginertia="0.002 0.003 0.001"/>
            <body name="tip" pos="0 0 0.05">
              <inertial pos="0 0.01 0.02" mass="0.3" diaginertia="0.001 0.001 0.002"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="j2" gear="2" forcerange="-3 3" forcelimited="true"/></actuator>
</mujoco>"""


@wp.kernel
def _rnea_kernel(
    states: wp.array3d(dtype=wp.float32),  # (rows, 3, dofs): q, qd, qdd
    actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    link_inertias: wp.array1d(dtype=wp.mat33),
    out: wp.array2d(dtype=wp.float32),
):
    row = wp.tid()
    q, qd = wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float), wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float)
    qdd = wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float)
    for j in range(states.shape[2]):
        q[j] = states[row, 0, j]
        qd[j] = states[row, 1, j]
        qdd[j] = states[row, 2, j]
    tau = rnea_func(
        q,
        qd,
        qdd,
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_types,
        joint_axes,
        parent_joint_transforms,
        parent_joint_indices,
        topological_order_joint_indices,
        link_parent_joint_indices,
        link_masses,
        link_local_com,
        link_inertias,
    )
    for j in range(states.shape[2]):
        out[row, j] = tau[j]


def _rnea(spec: RobotSpec, states: np.ndarray, device: str = "cpu") -> np.ndarray:
    """`rnea_func` of `(rows, 3, dofs)` states."""
    t = spec.get_tensors(device)
    arrays = [t.actuated_joint_indices, t.mimic_actuated_joint_indices, t.mimic_multipliers, t.mimic_offsets]
    arrays += [t.joint_types, t.joint_axes, t.parent_joint_transforms, t.parent_joint_indices]
    arrays += [t.topological_order_joint_indices, t.link_parent_joint_indices, t.link_masses]
    arrays += [t.link_local_com_positions, t.link_inertias]
    out = wp.zeros(states.shape[::2], dtype=wp.float32, device=device)
    wp.launch(
        _rnea_kernel, len(states), [wp.array(states, dtype=wp.float32, device=device), *arrays], [out], device=device
    )
    return out.numpy()


def _two_link_torque(q, qd, qdd, m1, m2, l1, l2, g=9.81):
    """Closed-form inverse dynamics of the point-mass planar arm (angles about +y, gravity along -z)."""
    q1, q2 = q
    c2, s2 = np.cos(q2), np.sin(q2)
    M = np.array(
        [
            [m1 * l1**2 + m2 * (l1**2 + l2**2 + 2 * l1 * l2 * c2), m2 * (l2**2 + l1 * l2 * c2)],
            [m2 * (l2**2 + l1 * l2 * c2), m2 * l2**2],
        ]
    )
    h = m2 * l1 * l2 * s2
    C = np.array([-h * (2 * qd[0] * qd[1] + qd[1] ** 2), h * qd[0] ** 2])
    # a positive rotation about +y turns x toward -z: the height is -l sin(q), so holding against gravity takes -cos
    G = -np.array([(m1 * l1 + m2 * l1) * np.cos(q1) + m2 * l2 * np.cos(q1 + q2), m2 * l2 * np.cos(q1 + q2)]) * g
    return M @ qdd + C + G


class TestRnea:
    def test_matches_closed_form_two_link(self):
        m1, m2, l1, l2 = 1.5, 0.7, 0.4, 0.3
        spec = RobotSpec.parse_urdf(TWO_LINK_URDF.format(m1=m1, m2=m2, l1=l1, l2=l2, mimic=""))
        assert spec.actuated_joint_effort_limits.tolist() == [10.0, 5.0]
        states = np.random.default_rng(0).uniform(-2.0, 2.0, (16, 3, 2)).astype(np.float32)
        expected = np.stack([_two_link_torque(*s, m1, m2, l1, l2) for s in states.astype(np.float64)])
        devices = ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]
        for device in devices:
            np.testing.assert_allclose(_rnea(spec, states, device), expected, rtol=1e-4, atol=1e-4)

    def test_matches_mujoco_inverse_dynamics(self):
        mujoco = pytest.importorskip("mujoco")
        spec = RobotSpec.parse_mjcf(_MJCF)
        np.testing.assert_allclose(spec.actuated_joint_effort_limits, [5.0, 6.0, np.inf])
        model = mujoco.MjModel.from_xml_string(_MJCF)
        data = mujoco.MjData(model)
        states = np.random.default_rng(2).uniform(-1.0, 1.0, (16, 3, 3)).astype(np.float32)
        order = [model.joint(name).dofadr[0] for name in spec.actuated_joint_names]
        expected = []
        for q, qd, qdd in states.astype(np.float64):
            data.qpos[order], data.qvel[order], data.qacc[order] = q, qd, qdd
            mujoco.mj_inverse(model, data)
            expected.append(data.qfrc_inverse[order].copy())
        np.testing.assert_allclose(_rnea(spec, states), expected, rtol=1e-4, atol=1e-4)
