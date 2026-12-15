from pathlib import Path

import numpy as np
import yaml

from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.xform.numpy import pose7_to_tf_mat


ROD_URDF = """<robot name="rod">
  <link name="base"/>
  <link name="rod"><collision><origin xyz="0 0 0.2"/><geometry><box size="0.1 0.1 0.4"/></geometry></collision></link>
  <link name="tip"/>
  <joint name="j" type="revolute"><parent link="base"/><child link="rod"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="tip_joint" type="fixed"><parent link="rod"/><child link="tip"/><origin xyz="0 0 0.4"/></joint>
</robot>"""


class TestLinkCapsules:
    def test_baked_capsules_load_and_transform_to_world(self, tmp_path: Path):
        """Baked capsules skip fitting and unknown links; world endpoints are the link poses applied to them."""
        path = tmp_path / "capsules.yml"
        capsules = {"rod": {"a": [0.0, 0.0, 0.05], "b": [0.0, 0.0, 0.35], "radius": 0.06}}
        path.write_text(
            yaml.safe_dump({"link_capsules": {**capsules, "missing": {"a": [0] * 3, "b": [1] * 3, "radius": 1}}})
        )
        spec = RobotSpec.parse(ROD_URDF, load_link_capsules=True, link_capsules_path=path)
        rod = spec.link_names.index("rod")
        np.testing.assert_allclose(spec.local_link_capsule_endpoints[rod], [[0, 0, 0.05], [0, 0, 0.35]])
        np.testing.assert_allclose(spec.link_capsule_radii, [0.0, 0.06, 0.0])
        robot = Robot(spec)
        state = robot.transform_collision_capsules(robot.state(q=np.array([[0.4], [-0.7]])))
        assert state.is_fk_computed
        assert state.is_capsules_computed
        T_world_link = pose7_to_tf_mat(state.T_world_link.numpy())
        local = np.concatenate([spec.local_link_capsule_endpoints, np.ones((3, 2, 1))], axis=-1)
        expected = np.einsum("blij,lkj->blki", T_world_link, local)[..., :3]
        np.testing.assert_allclose(state.link_capsule_endpoint_a_world.numpy(), expected[:, :, 0], atol=1e-6)
        np.testing.assert_allclose(state.link_capsule_endpoint_b_world.numpy(), expected[:, :, 1], atol=1e-6)
        np.testing.assert_allclose(
            state.link_capsule_endpoint_b_world.numpy()[0, rod], [0, -0.35 * np.sin(0.4), 0.35 * np.cos(0.4)], atol=1e-6
        )
        bare = Robot(RobotSpec.parse(ROD_URDF))  # no meshes, capsules or spheres: both transforms are no-ops
        state = bare.state()
        assert bare.transform_collision_capsules(state) is state
        assert bare.transform_collision_spheres(state) is state
        assert not state.is_capsules_computed
        assert not state.is_collision_spheres_computed
        assert bare.link_names == ["base", "rod", "tip"]
        assert bare.num_actuated_joints == 1
