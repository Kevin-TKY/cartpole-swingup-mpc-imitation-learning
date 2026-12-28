import unittest
from unittest.mock import patch

import numpy as np
import torch

import dagger
import env
import il
import mpc
import ppo
import visualize


def setUpModule():
    torch.set_num_threads(1)


class Planning(unittest.TestCase):
    def test_step_rewards_current_state(self):
        sim = env.CartPoleSwingUp()
        s = sim.reset(seed=5)
        torch.testing.assert_close(sim.reset(seed=5), s)
        a = torch.tensor([0.5])
        next_s, r, done = sim.step(a)
        self.assertFalse(done)
        torch.testing.assert_close(next_s, env.dynamics(s, a))
        self.assertEqual(r, env.reward(s, a).item())
        self.assertEqual(r, mpc.plan_return(s, a[None]).item())

    def test_exits_and_timeouts(self):
        sim = env.CartPoleSwingUp()
        sim.reset(seed=1)
        sim.state[0] = env.X_LIMIT + 1
        self.assertTrue(sim.step(0)[2])
        sim.reset(seed=1)
        sim.t = env.MAX_STEPS - 1
        self.assertTrue(sim.step(0)[2])

    def test_gradient_through_dynamics(self):
        state = torch.tensor([0.0, 2.8, -0.1, 0.3], dtype=torch.float64)
        actions = torch.linspace(-0.3, 0.4, 6, dtype=torch.float64).reshape(-1, 1).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a: mpc.plan_return(state, a), (actions,)))

    def test_bounded_warm_start(self):
        expert = mpc.FOMPC(mpc.MPCConfig(horizon=4, n_iters=1))
        expert.actions = torch.tensor([[3.0], [-4.0], [2.0], [-2.0]])
        with patch.object(mpc, "plan_return_compiled", mpc.plan_return):
            a = expert.act(torch.zeros(4))
        self.assertFalse(a.requires_grad or expert.actions.requires_grad)
        self.assertEqual(a.item(), 1.0)
        self.assertEqual(expert.actions.flatten().tolist(), [-1.0, 1.0, -1.0, -1.0])

    def test_upright_uses_full_horizon(self):
        states = np.zeros((3, 4))
        states[0, 1] = np.pi
        self.assertEqual(visualize.upright_fraction(states), 2 / env.MAX_STEPS)


class Imitation(unittest.TestCase):
    def test_frame_history_resets(self):
        idx = dagger.stack_index_ragged([1, 3, 2])
        np.testing.assert_array_equal(
            idx, [[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 3], [4, 4, 4], [4, 4, 5]]
        )
        np.testing.assert_array_equal(dagger.stack_index_ragged([5, 5]), il.stack_index(2, 5))

    def test_learner_acts_expert_labels(self):
        learner = lambda obs: torch.ones((1, 1))
        with patch.object(dagger, "FOMPC") as planner:
            planner.return_value.act.return_value = torch.tensor([-1.0])
            frames, actions, states, _ = dagger.dagger_episode(learner, seed=7, beta=0.0)
        self.assertEqual(len(frames), len(states))
        self.assertEqual(actions.shape, (len(states), 1))
        self.assertTrue((actions == -1).all())
        expected = env.dynamics(torch.tensor(states[0]), torch.ones(1))
        np.testing.assert_allclose(states[1], expected.numpy())

    def test_evaluation_preserves_mode(self):
        policy = torch.nn.Sequential(il.Encoder(), il.action_head()).eval()
        with patch.object(il, "rollout", return_value=(torch.zeros((1, 4)), 1.0)):
            il.evaluate(policy, 1)
        self.assertFalse(policy.training)


class FineTuning(unittest.TestCase):
    def test_timeout_bootstraps_without_crossing_reset(self):
        adv, returns = ppo.compute_gae(
            torch.tensor([1.0, 1.0, 4.0]),
            torch.zeros(3),
            torch.tensor([0.0, 3.0, 9.0]),
            torch.tensor([False, False, True]),
            torch.tensor([False, True, True]),
            gamma=1.0,
            gae_lambda=1.0,
        )
        torch.testing.assert_close(adv, torch.tensor([5.0, 4.0, 4.0]))
        torch.testing.assert_close(returns, adv)

    def test_clip_handles_both_advantage_signs(self):
        z = torch.zeros(2)
        loss, _ = ppo.clipped_loss(
            torch.tensor([2.0, 0.5]).log(), z, torch.tensor([1.0, -1.0]), z, z
        )
        self.assertAlmostEqual(loss.item(), -0.2)

    def test_kl_feedback(self):
        self.assertEqual(
            [ppo.adapt_kl_beta(1.0, d, 0.01) for d in (0.001, 0.01, 0.02)], [0.5, 1.0, 2.0]
        )

    def test_saturated_action_has_finite_log_probability(self):
        obs = torch.zeros((2, 3, 84, 84), dtype=torch.uint8)
        a, _, lp, _ = ppo.ActorCritic().action_value(obs, torch.tensor([[-50.0], [50.0]]))
        self.assertTrue(torch.isfinite(lp).all())
        self.assertEqual(a.flatten().tolist(), [-1.0, 1.0])
