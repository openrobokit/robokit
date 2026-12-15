"""HOI tracking's scene: its floor under the objects' lowest reference states."""

import numpy as np
import pytest


pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")  # the MuJoCo it brings: an older MjSpec reads no strings
mujoco = pytest.importorskip("mujoco")
from robokit.tasks.dex.hoi_tracking import build_scene  # noqa: E402


pytestmark = pytest.mark.torch


HAND = """<mujoco><worldbody><body name="hand"><joint name="right_pos_z" type="slide" axis="0 0 1"/>
<geom type="box" size="0.02 0.02 0.005"/></body></worldbody></mujoco>"""


class TestHoiTrackingScene:
    @pytest.mark.regression("#856")
    def test_floor_under_the_lowest_state(self):  # under the first, it blocked a marker carried 49 cm down (HOT3D)
        trimesh = pytest.importorskip("trimesh")
        path = np.array([[0.0, 0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0]])
        scene = build_scene([mujoco.MjSpec.from_string(HAND)], [{"qpos": path}], [[trimesh.creation.box((0.04,) * 3)]])
        model = scene.model[0].compile()
        assert model.geom_pos[model.geom("floor").id][2] == pytest.approx(0.0, abs=1e-6)  # the box's bottom at 0.02

    @pytest.mark.regression("#860")
    def test_articulation_kept(self):  # added to the hands' spec, `MjSpec.copy` dropped it: ARCTIC's knob fell off
        trimesh = pytest.importorskip("trimesh")
        path = np.zeros((2, 1 + 14))
        path[:, [4, 11]] = 1.0  # both parts' identity rotations
        path[1, [1, 8]] = 0.05  # moved: free, not held still
        box = trimesh.creation.box((0.04,) * 3)
        scene = build_scene(
            [mujoco.MjSpec.from_string(HAND)],
            [{"qpos": path}],
            [[box, box]],
            articulation=[[{"base": 0, "part": 1, "points": np.array([(0, 0, 0), (0, 0, 0.1)]), "range": (0.0, 1.0),
                            "rest": np.array([0.0, 0, 0, 1, 0, 0, 0]), "friction": 0.0, "damping": 0.0,
                            "impedance": None, "mass": None}]],
        )  # fmt: skip
        model = scene.model[0].compile()
        assert model.body_parentid[model.body("object_1").id] == model.body("object_0").id
        assert model.jnt_type[model.joint("object_1").id] == mujoco.mjtJoint.mjJNT_HINGE

    @pytest.mark.regression("#860")
    def test_still_object_held(self):  # free, ParaHome's objects fell off counters the scene lacks and blew up
        trimesh = pytest.importorskip("trimesh")
        path = np.zeros((2, 1 + 14))
        path[:, [4, 11]] = 1.0
        path[:, 10] = 0.5  # the second 50 cm over the floor under the first, both still: it alone held
        box = trimesh.creation.box((0.04,) * 3)
        scene = build_scene([mujoco.MjSpec.from_string(HAND)], [{"qpos": path}], [[box, box]])
        assert [e.name2 for e in scene.model[0].equalities] == ["object_1"]

    @pytest.mark.regression("#867")
    def test_objects_collide(self):  # objects passed through each other: OakInk2's apple slice sank into its scale
        trimesh = pytest.importorskip("trimesh")
        path = np.zeros((2, 1 + 14))
        path[:, [4, 11]] = 1.0
        path[:, [1, 8]] = 0.2  # both away from the hand
        path[:, 10] = 0.04  # the second box on the first
        path[1, 8] = 0.25  # moved: free, not held still
        box = trimesh.creation.box((0.04,) * 3)
        model = build_scene([mujoco.MjSpec.from_string(HAND)], [{"qpos": path}], [[box, box]]).model[0].compile()
        data = mujoco.MjData(model)
        data.qpos[:] = path[0]
        mujoco.mj_step(model, data, 300)
        assert data.qpos[10] == pytest.approx(0.04, abs=0.005)
