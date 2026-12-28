"""Behavior cloning from pixels: a small CNN on 3 stacked 84x84 grayscale frames -> action.

Trains the whole CNN end to end on (frames, MPC action) pairs.

    python il.py
"""

from __future__ import annotations

import argparse
import os
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn

from collect import to_gray
from env import DT, MAX_STEPS, CartPoleSwingUp

N_STACK = 3
DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)


class Encoder(nn.Module):
    """(B, 3, 84, 84) uint8 frames -> (B, feat) features (Nature-DQN conv sizes, narrower)."""

    def __init__(self, feat: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(N_STACK, 16, 8, stride=4),
            nn.ReLU(),  # 84 -> 20
            nn.Conv2d(16, 32, 4, stride=2),
            nn.ReLU(),  # 20 -> 9
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),  # 9 -> 7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, feat),
            nn.ReLU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames.float() / 255.0)


def action_head(feat: int = 128) -> nn.Module:
    return nn.Sequential(nn.Linear(feat, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())


def stack_index(n_episodes: int, T: int) -> np.ndarray:
    """(n_episodes * T, 3) flat frame indices [t-2, t-1, t] per episode; frame 0 repeats at the start."""
    t = np.arange(T)
    offsets = np.stack([np.maximum(t - k, 0) for k in reversed(range(N_STACK))], axis=-1)
    return (np.arange(n_episodes)[:, None, None] * T + offsets).reshape(-1, N_STACK)


def fit(model, params, frames, idx, targets, epochs, lr=1e-3, batch_size=256, on_epoch=None):
    """MSE regression of model(frames[idx]) onto targets with Adam over `params`.

    Parameter model: nn.Module, (B, 3, 84, 84) uint8 frames -> (B, 1) actions
    Parameter params: parameters to optimize
    Parameter frames: uint8 Tensor of shape (n_frames, 84, 84)
    Parameter idx: LongTensor of shape (N, 3), frame indices of each sample's stack
    Parameter targets: Tensor of shape (N, 1), the MPC action for each sample
    Parameter on_epoch: optional callback (epoch: int, mean_loss: float) -> None
    """
    opt = torch.optim.Adam(params, lr=lr)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(idx))
        total = 0.0
        for b in perm.split(batch_size):
            predictions = model(frames[idx[b]])
            loss = nn.functional.mse_loss(predictions, targets[b])

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if on_epoch is not None:
            on_epoch(epoch, total / len(idx))


@torch.no_grad()
def rollout(policy, seed: int, frames: list | None = None) -> tuple[torch.Tensor, float]:
    """Run the pixel policy for one episode. Returns visited states (T, 4) and total reward.
    If `frames` is a list, the RGB image of every visited state is appended to it."""
    env = CartPoleSwingUp(image_size=84)
    state, done, total = env.reset(seed=seed), False, 0.0
    img = env.render()
    buf, states = [to_gray(img)] * N_STACK, []
    while not done:
        if frames is not None:
            frames.append(img)
        obs = torch.as_tensor(np.stack(buf[-N_STACK:]))[None].to(DEVICE)
        states.append(state)
        state, r, done = env.step(policy(obs)[0].cpu())
        total += r
        img = env.render()
        buf.append(to_gray(img))
    return torch.stack(states), total


def evaluate(policy, n: int = 5, seed: int = 10_000) -> tuple[float, float, float]:
    """Mean return, episode length (< MAX_STEPS if the cart left the view), and fraction of
    all MAX_STEPS steps spent upright (cos(theta) > 0.95)."""
    was_training = policy.training
    policy.eval()
    returns, lengths, upright = [], [], []
    for i in range(n):
        states, total = rollout(policy, seed + i)
        returns.append(total)
        lengths.append(len(states))
        upright.append((torch.cos(states[:, 1]) > 0.95).sum().item() / MAX_STEPS)
    policy.train(was_training)
    return float(np.mean(returns)), float(np.mean(lengths)), float(np.mean(upright))


def main(
    data: str = "data/mpc_demos.npz",
    epochs: int = 30,
    lr: float = 1e-3,
    eval_every: int = 5,
    n_eval: int = 5,
    save: str | None = None,
    save_gif: str | None = None,
    seed: int = 0,
) -> nn.Module:
    """Train a pixel BC policy on the demos in `data` (optionally save it and a gif). Returns the policy."""
    torch.manual_seed(seed)
    with np.load(data) as demos:
        actions = torch.as_tensor(demos["actions"])
        n_eps, T = actions.shape[:2]
        frames = torch.as_tensor(demos["frames"]).reshape(-1, 84, 84).to(DEVICE)
        demo_return = float(demos["returns"].mean())
    idx = torch.as_tensor(stack_index(n_eps, T))
    actions = actions.reshape(-1, 1).to(DEVICE)
    print(f"{n_eps} episodes, {len(idx)} samples, MPC return={demo_return:.1f}, device={DEVICE}")

    policy, start = nn.Sequential(Encoder(), action_head()).to(DEVICE), time.perf_counter()

    def log(epoch, loss):
        msg = f"[bc]    epoch={epoch:3d} mse={loss:.4f} time={time.perf_counter() - start:.0f}s"
        if epoch % eval_every == 0:
            ret, length, upright = evaluate(policy, n_eval)
            msg += f" eval_return={ret:.1f} steps={length:.0f} upright={upright:.2f}"
        print(msg, flush=True)

    fit(
        policy,
        [p for p in policy.parameters() if p.requires_grad],
        frames,
        idx,
        actions,
        epochs,
        lr,
        on_epoch=log,
    )
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        torch.save(policy.state_dict(), save)
    if save_gif:
        os.makedirs(os.path.dirname(save_gif) or ".", exist_ok=True)
        gif_frames = []
        rollout(policy, seed=10_000, frames=gif_frames)
        imageio.mimsave(save_gif, gif_frames, duration=round(1000 * DT), loop=0)
        print(f"saved {save_gif}")
    return policy.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/mpc_demos.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--n-eval", type=int, default=5)
    parser.add_argument("--save", type=str, default=None, help="path for the policy state_dict")
    parser.add_argument(
        "--save-gif", type=str, default=None, help="gif of the final policy on the first eval seed"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(
        args.data,
        args.epochs,
        args.lr,
        args.eval_every,
        args.n_eval,
        args.save,
        args.save_gif,
        args.seed,
    )
