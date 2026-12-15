import math
from importlib import import_module

import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from robokit.tasks.dex import pen_spin  # noqa: E402


def _sgs(rows: int, history: int) -> pen_spin.Spin:
    """The task's state with only the SGS buffers `record` uses (no simulator)."""
    env = pen_spin.Spin.__new__(pen_spin.Spin)
    env.config, env.device = pen_spin.PenSpinConfig(sgs_history=history, device="cpu"), torch.device("cpu")
    env.lib = {"q": torch.zeros(rows, 22)}
    env.outcomes, env.count, env.cursor = torch.zeros(rows + 1, history), torch.zeros(rows + 1, dtype=torch.long), None
    env.cursor = torch.zeros(rows + 1, dtype=torch.long)
    env.log = {}
    return env


class TestPenSpin:
    def test_unwrap_follows_the_predicted_branch(self):
        """A pen turning past pi keeps counting; the predicted change picks the branch of a half turn."""
        previous = torch.tensor([3.0, -3.0, 0.0])
        wrapped = torch.tensor([-3.0, 3.0, math.pi - 0.1])
        out = pen_spin._unwrap(previous, wrapped, torch.tensor([0.3, -0.3, -3.0]))
        torch.testing.assert_close(out, torch.tensor([2 * math.pi - 3.0, 3.0 - 2 * math.pi, -math.pi - 0.1]))

    def test_sgs_record_keeps_each_rows_last_outcomes_in_order(self):
        """Duplicate rows in one call fill their ring buffer in world order, as HandSpin's sampler's `update`."""
        env = _sgs(rows=3, history=4)
        env.row, env.slice = torch.tensor([1, 1, 2, 1, 0, 1, 1]), torch.zeros(7, dtype=torch.long)
        env.pending = torch.ones(7, dtype=torch.bool)
        mask = torch.tensor([True, True, True, True, False, True, True])
        env.record(mask, torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]))
        assert env.count[:3].tolist() == [0, 4, 1]  # row 1: five outcomes, the last four kept
        assert env.outcomes[1].tolist() == [1.0, 0.0, 1.0, 0.0]  # HandSpin's sampler's buffer
        assert int(env.cursor[1]) == 1
        assert env.outcomes[2].tolist() == [1.0, 0.0, 0.0, 0.0]
        assert not env.pending[mask].any()
        assert env.log["first_goal_sgs"].tolist() == [4.0, 6.0]

    def test_mujoco_scene_is_newtons(self):
        """HandSpin's drives (a PD servo a joint), solver options and pen, and the sensors the task reads, in order."""
        mujoco = pytest.importorskip("mujoco")
        if "mjSENS_CONTACT" not in mujoco.mjtSensor.__members__:
            with pytest.raises(RuntimeError, match="needs MuJoCo contact sensors"):
                pen_spin.scene_spec()
            return
        m = pen_spin.scene_spec().compile()
        assert (m.nu, m.njnt, m.opt.timestep) == (22, 23, 1 / 480)
        pip = m.actuator("right_index_PIP")
        torch.testing.assert_close(
            torch.tensor([pip.gainprm[0], -pip.biasprm[2]]),
            torch.tensor([0.01584, 0.000698], dtype=torch.float64) * 180 / math.pi,
        )
        pen = m.body("pen").id
        expected = torch.tensor([1.50608e-4, 1.50608e-4, 8.25787e-7], dtype=torch.float64)
        torch.testing.assert_close(torch.tensor(m.body_inertia[pen]), expected, rtol=1e-5, atol=0)
        if "mjDSBL_MULTICCD" in mujoco.mjtDisableBit.__members__:
            assert mujoco.mjtDisableBit.mjDSBL_MULTICCD & m.opt.disableflags
        else:  # before MuJoCo 3.8, multi-CCD is opt-in
            assert not mujoco.mjtEnableBit.mjENBL_MULTICCD & m.opt.enableflags
        hand = pen_spin.HAND
        names = [f"q_{j}" for j in hand.joint_names] + [f"qd_{j}" for j in hand.joint_names]
        names += [f"pen_{link}" for link in hand.contact_links]
        assert [m.sensor(i).name for i in range(m.nsensor)] == names
        assert m.sensor_dim.tolist() == [1] * 44 + [3] * len(hand.contact_links)

    def test_camera_renders_the_reference_crop(self):
        """The 192 x 144 crop: cut at (69, 1) of 262 x 146; robokit renders that image's x 68-261 only."""
        view = import_module("robokit.examples.rl.dex.04_pen_spin").view()
        assert (view["render"], view["origin"], view["tile"], view["cut"]) == ((262, 146), (69, 1), (194, 146), (1, 1))
        torch.testing.assert_close(
            torch.tensor(view["K"][0, 0]), torch.tensor(151.5334, dtype=torch.float64), rtol=1e-5, atol=0
        )
