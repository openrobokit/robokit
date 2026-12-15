"""Let CPU runs import the hand-eye package, whose mask term imports `nvdiffrast` at module level."""

import pytest
import trimesh

from robokit.robo import Robot
from tests.helpers.hand_eye_calibration import nvdiffrast_stub


nvdiffrast_stub.install()


@pytest.fixture(scope="session")
def mesh_robot(tmp_path_factory: pytest.TempPathFactory) -> Robot:
    """Four boxes on two revolute joints, the last on a prismatic joint mimicking the second at half rate."""
    directory = tmp_path_factory.mktemp("mesh_robot")
    for i, extents in enumerate([(0.4, 0.25, 0.3), (0.15, 0.5, 0.2), (0.3, 0.3, 0.35), (0.1, 0.1, 0.2)]):
        trimesh.creation.box(extents=extents).export(directory / f"box{i}.obj")
    links = "".join(
        f'<link name="{name}"><visual>{origin}<geometry><mesh filename="box{i}.obj"/></geometry></visual></link>'
        for i, (name, origin) in enumerate(
            [("base", '<origin xyz="-0.25 0 0"/>'), ("arm", ""), ("hand", ""), ("finger", "")]
        )
    )
    limit = '<limit lower="-1" upper="1" effort="1" velocity="1"/>'
    joints = (
        f'<joint name="j0" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="0.25 0 0"/>'
        f'<axis xyz="0 0 1"/>{limit}</joint>'
        f'<joint name="j1" type="revolute"><parent link="arm"/><child link="hand"/><origin xyz="0.2 0.1 0"/>'
        f'<axis xyz="0 1 0"/>{limit}</joint>'
        f'<joint name="j2" type="prismatic"><parent link="hand"/><child link="finger"/><origin xyz="0.1 0 0.15"/>'
        f'<axis xyz="1 0 0"/>{limit}<mimic joint="j1" multiplier="0.5" offset="0"/></joint>'
        '<link name="tip"/><joint name="tip" type="fixed"><parent link="finger"/><child link="tip"/></joint>'
    )
    (directory / "toy.urdf").write_text(f'<robot name="toy">{links}{joints}</robot>')
    return Robot.load(str(directory / "toy.urdf"), load_meshes=True)
