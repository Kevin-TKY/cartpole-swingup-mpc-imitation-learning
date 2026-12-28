"""Collect MPC demonstrations: grayscale frames, states and actions for each episode.

python collect.py --episodes 150 --workers 8      # -> data/mpc_demos.npz
python collect.py --horizon 15 --n-iters 25 --out data/mpc_demos_H15_N25.npz
"""

from __future__ import annotations

import argparse
import os
import time
from functools import partial
from multiprocessing import get_context

import numpy as np
import torch

from env import MAX_STEPS, CartPoleSwingUp
from mpc import FOMPC, MPCConfig, run_episode


def to_gray(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (H, W) uint8 grayscale."""
    return (img @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)


def collect_one(
    seed: int,
    image_size: int = 84,
    cfg: MPCConfig | None = None,
    initial_state=None,
    random_init: bool = False,
):
    torch.set_num_threads(1)  # one thread per worker process
    frames = []
    mpc = FOMPC(cfg if cfg is not None else MPCConfig())
    states, actions, total = run_episode(
        CartPoleSwingUp(image_size),
        mpc,
        seed=seed,
        frames=frames,
        initial_state=initial_state,
        random_init=random_init,
    )
    print(f"seed={seed:4d} return={total:.1f}", flush=True)
    return np.stack([to_gray(f) for f in frames]), states.numpy(), actions.numpy(), total


def main(
    horizon: int = MPCConfig.horizon,
    n_iters: int = MPCConfig.n_iters,
    lr: float = MPCConfig.lr,
    episodes: int = 150,
    workers: int = 8,
    out: str = "data/mpc_demos.npz",
    initial_state: list[float] | None = None,
    random_init: bool = False,
) -> str:
    """Collect `episodes` MPC demonstrations in parallel and save them to `out`. Returns `out`."""
    cfg = MPCConfig(horizon=horizon, n_iters=n_iters, lr=lr)
    print(f"MPC config: horizon={cfg.horizon} n_iters={cfg.n_iters} lr={cfg.lr}", flush=True)
    if initial_state is not None:
        print(f"initial_state={initial_state}", flush=True)
    start = time.perf_counter()
    if workers < 1 or episodes < 1:
        raise ValueError("workers and episodes must be positive")
    sample = partial(collect_one, cfg=cfg, initial_state=initial_state, random_init=random_init)
    if workers == 1:
        eps = list(map(sample, range(episodes)))
    else:
        with get_context("spawn").Pool(workers) as pool:
            eps = pool.map(sample, range(episodes))
    elapsed = time.perf_counter() - start
    print(
        f"collected {episodes} episodes in {elapsed:.1f}s "
        f"({elapsed / 60:.1f} min, {elapsed / episodes:.2f}s/episode)"
    )
    # Episodes where the cart left the view end early; keep only full-length ones so the
    # arrays stack to (episodes, MAX_STEPS, ...).
    full = [ep for ep in eps if len(ep[2]) == MAX_STEPS]
    if len(full) < len(eps):
        print(
            f"dropped {len(eps) - len(full)}/{len(eps)} episodes that ended early (cart left the view)"
        )
    if not full:
        raise SystemExit("no full-length episodes collected; try a stronger MPC config")
    frames, states, actions, returns = zip(*full)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(
        out,
        frames=np.stack(frames),
        states=np.stack(states),
        actions=np.stack(actions),
        returns=np.array(returns),
    )
    print(f"saved {out}  mean return={np.mean(returns):.1f}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default="data/mpc_demos.npz")
    parser.add_argument("--horizon", type=int, default=MPCConfig.horizon)
    parser.add_argument("--n-iters", type=int, default=MPCConfig.n_iters)
    parser.add_argument("--lr", type=float, default=MPCConfig.lr)
    parser.add_argument(
        "--initial_state",
        type=str,
        default=None,
        help='Initial state [x, theta, x_dot, theta_dot] as comma-separated values (theta in radians). Example: --initial_state "0,3.14159,0,0"',
    )
    parser.add_argument(
        "--random_init",
        action="store_true",
        help="If set, start each episode with a random initial state instead of the default position.",
    )
    args = parser.parse_args()
    initial_state = (
        [float(x) for x in args.initial_state.split(",")] if args.initial_state else None
    )
    main(
        args.horizon,
        args.n_iters,
        args.lr,
        args.episodes,
        args.workers,
        args.out,
        initial_state,
        args.random_init,
    )
