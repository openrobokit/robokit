"""FastSAC's actor on the CPU: its MLP, its starting policy and its squashed log-probabilities in the env's units."""

import math

import pytest
import torch

from robokit.helpers.rl.fastsac import Actor, FastSACConfig


pytestmark = pytest.mark.torch


class TestActor:
    def test_starts_centered_at_the_middle_std(self):
        """A zeroed output layer acts 0 and samples at the log-std range's middle."""
        config = FastSACConfig(actor_width=16, log_std_range=(-4.0, 0.0))
        actor = Actor(3, torch.tensor([2.0, 0.5]), config)
        obs = torch.randn(4000, 3)
        assert not actor(obs).any()
        torch.manual_seed(0)
        u, _ = actor.sample(obs)
        assert u.shape == (4000, 2)
        assert u.abs().max() < 1
        torch.testing.assert_close(u.atanh().std(0), torch.full((2,), math.exp(-2.0)), rtol=0.05, atol=0)
        assert "bound" in actor.state_dict()
