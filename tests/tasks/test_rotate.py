from dataclasses import replace

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")  # robokit.sim.Sim
pytestmark = pytest.mark.torch

from robokit.env import Env, Observation, Use  # noqa: E402
from robokit.tasks.dex import rotate  # noqa: E402


class TestRotate:
    def test_worlds_split_evenly_over_the_sizes(self):
        with pytest.raises(ValueError, match="3 worlds do not split evenly over 8 sizes"):
            Env(replace(rotate.ROTATE, num_envs=3))

    def test_real_hand_gets_the_task_frames_and_targets(self):
        """On real readings, the policy sees the frames a hand-tested rollout built, and the hand gets its targets."""
        mjm = rotate.SPEC.scenes(scales=(1.0,))[0].compile()
        lo, hi = mjm.actuator_ctrlrange.T
        rng = np.random.default_rng(0)
        readings = [(rng.uniform(lo, hi), rng.normal(0.0, 3.0, (5, 3))) for _ in range(6)]
        actions = rng.uniform(-1.0, 1.0, (5, 22))

        class Hand:  # a stand-in real hand: the k-th read gets `readings[k]`
            device, joint_names, reads, sent = (
                "cpu",
                tuple(mjm.joint(int(j)).name for j in mjm.actuator_trnid[:, 0]),
                0,
                [],
            )

            def get_measurement(self):
                q, force = readings[min(self.reads, len(readings) - 1)]
                self.reads += 1
                return {"q": torch.tensor(q, dtype=torch.float32)[None], "force": torch.tensor(force)[None].float()}

            def send_command(self, q):
                self.sent.append(q[0].numpy().astype(np.float64))

        hand = Hand()
        real = replace(
            rotate.ROTATE,
            num_envs=1,
            scene=None,
            devices={"hand": hand},
            observations={"policy": [Observation(rotate.History.observation)]},
            components={**rotate.ROTATE.components, "policy/0": Use(rotate.History, qnoise=0.0, delay=0.0)},
        )
        env = Env(replace(real, dt=1e-3))  # no wait between the readings
        obs, frames, target, prev = env.reset()[0], [], readings[0][0], np.zeros(5)  # the rollout's own state
        for k, (q, force) in enumerate(readings):
            raw = np.zeros(5) if k == 0 else np.linalg.norm(force, axis=1).clip(0.0, 4.0)
            smooth, prev = 0.5 * raw + 0.5 * prev, raw
            frame = np.clip(np.concatenate([2 * (q - (lo + hi) / 2) / (hi - lo), target, smooth]), -5, 5)
            frames = [frame] * rotate.SPEC.hist if not frames else [*frames[1:], frame]
            torch.testing.assert_close(
                obs["policy"][0].double(), torch.tensor(np.concatenate(frames)), atol=1e-5, rtol=0
            )
            if k == len(actions):
                break
            obs, *_ = env.step(torch.tensor(actions[k], dtype=torch.float32)[None])
            target = np.clip(target + actions[k] / 24, 0.9 * lo, 0.9 * hi)
            np.testing.assert_allclose(hand.sent[-1], target, atol=1e-5)
        direct = Env(replace(real, components={**real.components, "action": Use(rotate.Target, direct=0.25)}))
        direct.reset()
        assert direct.component(rotate.Target).target.tolist() == [np.array(rotate.SPEC.q_default, np.float32).tolist()]
