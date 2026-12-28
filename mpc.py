"""First-order MPC: gradient ascent on an open-loop action sequence through the
differentiable dynamics, then execute the first action and warm-start the next solve.

    max_{a_0..a_{H-1}}  sum_t r(s_t, a_t)   s.t.  s_{t+1} = f(s_t, a_t),  |a_t| <= 1
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import imageio.v2 as imageio
import torch

from env import DT, MAX_STEPS, CartPoleSwingUp, dynamics, reward


@dataclass
class MPCConfig:
    horizon: int = 30
    n_iters: int = 40  # gradient steps per control step
    lr: float = 0.03
    seed: int = 0


def plan_return(state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Accumulate pre-action rewards while retaining gradients through the dynamics."""
    total = state.new_zeros(())
    for action in actions:
        total = total + reward(state, action)
        state = dynamics(state, action)
    return total


plan_return_compiled = torch.compile(plan_return)


class FOMPC:
    def __init__(self, cfg: MPCConfig = MPCConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self):
        # Small random init breaks the symmetry of the hanging-down start.
        g = torch.Generator().manual_seed(self.cfg.seed)
        self.actions = 0.1 * torch.randn(self.cfg.horizon, 1, generator=g)

    def act(self, state: torch.Tensor) -> torch.Tensor:
        """Optimize a bounded plan with Adam, execute its first action and shift the tail."""
        actions = self.actions.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([actions], lr=self.cfg.lr)
        for _ in range(self.cfg.n_iters):
            loss = -plan_return_compiled(state, actions)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                actions.clamp_(-1.0, 1.0)

        plan = actions.detach()
        self.actions = torch.cat((plan[1:], plan[-1:]), dim=0)
        return plan[0]


def run_episode(
    env,
    policy,
    seed: int | None = None,
    frames: list | None = None,
    initial_state=None,
    random_init: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Roll out `policy.act` in `env`. Returns states (T, 4), actions (T, 1), total reward.
    If `frames` is a list, the rendered image of every visited state is appended to it."""
    state, done, total = (
        env.reset(seed=seed, initial_state=initial_state, random_init=random_init),
        False,
        0.0,
    )
    states, actions = [], []
    while not done:
        if frames is not None:
            frames.append(env.render())
        a = policy.act(state)
        states.append(state)
        actions.append(a)
        state, r, done = env.step(a)
        total += r
    return torch.stack(states), torch.stack(actions), total


def main(
    horizon: int = MPCConfig.horizon,
    n_iters: int = MPCConfig.n_iters,
    lr: float = MPCConfig.lr,
    seed: int = 0,
    image_size: int = 84,
    save_gif: str | None = None,
    random_init: bool = False,
) -> float:
    """Run one MPC episode, print its stats (and optionally save a gif/mp4). Returns the total reward."""
    frames = [] if save_gif else None
    env = CartPoleSwingUp(image_size=image_size)
    mpc = FOMPC(MPCConfig(horizon=horizon, n_iters=n_iters, lr=lr))
    start = time.perf_counter()
    states, actions, total = run_episode(
        env, mpc, seed=seed, frames=frames, random_init=random_init
    )
    ms_per_step = 1000 * (time.perf_counter() - start) / len(actions)
    if save_gif:
        frames.append(env.render())
        kwargs = (
            {"loop": 0, "duration": round(1000 * DT)}
            if save_gif.endswith(".gif")
            else {"fps": round(1 / DT)}
        )
        os.makedirs(os.path.dirname(save_gif) or ".", exist_ok=True)
        imageio.mimsave(save_gif, frames, **kwargs)
        print(f"saved {save_gif}")
    cos = torch.cos(states[:, 1])
    print(
        f"H={horizon} N={n_iters}  return={total:.1f}  final cos(theta)={cos[-1]:.3f}  "
        f"upright fraction={(cos > 0.95).sum().item() / MAX_STEPS:.2f}  "
        f"ms/step={ms_per_step:.1f}",
        flush=True,
    )
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-gif", type=str, default=None, help="e.g. mpc.gif or mpc.mp4")
    parser.add_argument("--image-size", type=int, default=84)
    parser.add_argument("--horizon", type=int, default=MPCConfig.horizon)
    parser.add_argument("--n-iters", type=int, default=MPCConfig.n_iters)
    parser.add_argument("--lr", type=float, default=MPCConfig.lr)
    parser.add_argument(
        "--random_init",
        action="store_true",
        help="If set, start each episode with a random initial state instead of the default position.",
    )
    args = parser.parse_args()
    main(
        args.horizon,
        args.n_iters,
        args.lr,
        args.seed,
        args.image_size,
        args.save_gif,
        args.random_init,
    )
