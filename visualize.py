"""Controller evaluation and trajectory plots.

main: plot any of MPC, a pixel BC policy and a DAgger policy from the same initial state, one
      panel per state dimension plus one panel for the action.
evaluate_methods: mean ± std of return, upright fraction, episode length and action-selection
      time (ms/step) over several evaluation episodes, for MPC, BC and/or DAgger.
plot_dagger_curve: return and upright fraction vs DAgger round (from dagger.py --save-history).
plot_state_coverage: state-occupancy maps of the DAgger training set, round by round.

    python visualize.py --models mpc bc                                  # MPC vs BC (default)
    python visualize.py --models mpc --horizon 30 --n-iters 40           # MPC only
    python visualize.py --models bc --bc-ckpt ckpt/bc.pt            # BC only
    python visualize.py --models mpc bc dagger --dagger-ckpt ckpt/dagger.pt   # all three
    python visualize.py --models mpc bc dagger --eval-episodes 5          # + mean ± std table
    python visualize.py --dagger-history ckpt/dagger_history.json         # DAgger learning curve
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from collect import to_gray
from env import DT, MAX_STEPS, X_LIMIT, CartPoleSwingUp
from il import DEVICE, N_STACK, Encoder, action_head
from mpc import FOMPC, MPCConfig, run_episode

UPRIGHT_COS = (
    0.95  # "upright" means cos(theta) > 0.95 (|theta| < ~18 deg), as in il.evaluate / mpc.main
)


@torch.no_grad()
def rollout_il(
    policy: nn.Module, seed: int, times: list | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Like il.rollout, but also records actions. Returns states (T, 4), actions (T,), return.
    If `times` is a list, the seconds spent selecting each action (frame stack -> action) are appended."""
    env = CartPoleSwingUp(image_size=84)
    state, done, total = env.reset(seed=seed), False, 0.0
    buf = [to_gray(env.render())] * N_STACK
    states, actions = [], []
    while not done:
        start = time.perf_counter()
        obs = torch.as_tensor(np.stack(buf[-N_STACK:]))[None].to(DEVICE)
        a = policy(obs)[0].cpu()  # .cpu() waits for the GPU, so the timing is complete
        if times is not None:
            times.append(time.perf_counter() - start)
        states.append(state)
        actions.append(a)
        state, r, done = env.step(a)
        total += r
        buf.append(to_gray(env.render()))
    return torch.stack(states).numpy(), torch.stack(actions).numpy().reshape(-1), total


def load_policy(path: str) -> nn.Module:
    policy = nn.Sequential(Encoder(), action_head()).to(DEVICE)
    policy.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return policy.eval()


class _Timed:
    """Wraps a policy with .act(state) (e.g. FOMPC) and records the seconds each call takes."""

    def __init__(self, policy):
        self.policy, self.times = policy, []

    def act(self, state):
        start = time.perf_counter()
        a = self.policy.act(state)
        self.times.append(time.perf_counter() - start)
        return a


def upright_fraction(states: np.ndarray) -> float:
    """Fraction of all MAX_STEPS steps spent upright; steps after an early termination count as not upright."""
    return float((np.cos(states[:, 1]) > UPRIGHT_COS).sum() / MAX_STEPS)


def evaluate_episodes(
    policy: nn.Module | MPCConfig, n: int = 5, seed: int = 10_000
) -> dict[str, np.ndarray]:
    """Roll out `policy` from seeds seed, ..., seed + n - 1 (the same seeds as il.evaluate).

    `policy` is a pixel policy (nn.Module) or an MPCConfig (a fresh FOMPC per episode).
    Returns per-episode arrays of shape (n,): "return", "upright" (fraction of MAX_STEPS steps),
    "length" (steps before termination) and "ms_per_step" (mean action-selection time).
    """
    # Warm up once so one-time costs (torch.compile for MPC, GPU kernels for the CNN) are not timed.
    if isinstance(policy, MPCConfig):
        FOMPC(policy).act(CartPoleSwingUp(84).reset(seed=seed))
    else:
        with torch.no_grad():
            policy(torch.zeros(1, N_STACK, 84, 84, dtype=torch.uint8, device=DEVICE)).cpu()

    stats = {"return": [], "upright": [], "length": [], "ms_per_step": []}
    for i in range(n):
        if isinstance(policy, MPCConfig):
            mpc = _Timed(FOMPC(policy))
            states, _, ret = run_episode(CartPoleSwingUp(84), mpc, seed=seed + i)
            states, times = states.numpy(), mpc.times
        else:
            times = []
            states, _, ret = rollout_il(policy, seed + i, times=times)
        stats["return"].append(ret)
        stats["upright"].append(upright_fraction(states))
        stats["length"].append(len(states))
        stats["ms_per_step"].append(1000 * float(np.mean(times)))
    return {k: np.asarray(v, dtype=float) for k, v in stats.items()}


def evaluate_methods(
    models=("mpc", "bc", "dagger"),
    horizon: int = MPCConfig.horizon,
    n_iters: int = MPCConfig.n_iters,
    bc_ckpt: str = "ckpt/bc.pt",
    dagger_ckpt: str = "ckpt/dagger.pt",
    n_episodes: int = 5,
    seed: int = 10_000,
    out: str | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Evaluate each method in `models` on the same `n_episodes` initial states and print a
    mean ± std table (optionally saved to the csv `out`). Returns {method: evaluate_episodes(...)}."""
    results = {}
    if "mpc" in models:
        results[f"MPC H={horizon} N={n_iters}"] = evaluate_episodes(
            MPCConfig(horizon=horizon, n_iters=n_iters), n_episodes, seed
        )
    for model, ckpt in [("bc", bc_ckpt), ("dagger", dagger_ckpt)]:
        if model in models:
            name = f"{'BC' if model == 'bc' else 'DAgger'} {os.path.splitext(os.path.basename(ckpt))[0]}"
            results[name] = evaluate_episodes(load_policy(ckpt), n_episodes, seed)

    keys = ["return", "upright", "length", "ms_per_step"]
    width = max(len(name) for name in results) + 2
    print(
        f"\n{'method':<{width}}"
        + "".join(f"{k:>20}" for k in keys)
        + f"   ({n_episodes} episodes, mean ± std)"
    )
    for name, stats in results.items():
        cells = [f"{stats[k].mean():.2f} ± {stats[k].std():.2f}" for k in keys]
        print(f"{name:<{width}}" + "".join(f"{c:>20}" for c in cells))

    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["method", "episodes"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")]
            )
            for name, stats in results.items():
                writer.writerow(
                    [name, n_episodes]
                    + [f"{v:.4f}" for k in keys for v in (stats[k].mean(), stats[k].std())]
                )
        print(f"saved {out}")
    return results


def plot_dagger_curve(
    histories: dict[str, str | dict], out: str = "videos/dagger_curve.png"
) -> str:
    """Plot evaluation return and upright fraction vs DAgger round (round 0 = BC warm start).

    `histories` maps a legend label to a DAgger history: the json path written by
    dagger.main(save_history=...) or the loaded dict. Lines are means, bands ± one std over
    the evaluation episodes. Returns `out`.
    """
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, history in histories.items():
        if isinstance(history, str):
            with open(history) as f:
                history = json.load(f)
        rounds = np.asarray(history["round"])
        for ax, key in zip(axes, ("return", "upright")):
            values = np.asarray(history[key], dtype=float)  # (rounds + 1, n_eval)
            mean, std = values.mean(axis=1), values.std(axis=1)
            (line,) = ax.plot(rounds, mean, marker="o", label=label)
            ax.fill_between(rounds, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    for ax, ylabel in zip(axes, ("episode return", f"upright fraction (cos θ > {UPRIGHT_COS})")):
        ax.set_xlabel("DAgger round (0 = BC warm start)")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[1].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=9)
    fig.suptitle("DAgger evaluation per round (mean ± std over eval episodes)")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")
    return out


def main(
    models=("mpc", "bc"),
    horizon: int = MPCConfig.horizon,
    n_iters: int = MPCConfig.n_iters,
    bc_ckpt: str = "ckpt/bc.pt",
    dagger_ckpt: str = "ckpt/dagger.pt",
    seed: int = 10_000,
    out: str = "videos/visualize.png",
    wrap: bool = False,
) -> str:
    """Roll out each policy in `models` from the same seed and plot them together. Returns `out`."""
    # Each run: (states (T, 4), actions (T,), return, name, color). All start from the same seed.
    runs = []
    if "mpc" in models:
        mpc = FOMPC(MPCConfig(horizon=horizon, n_iters=n_iters))
        s, a, ret = run_episode(CartPoleSwingUp(84), mpc, seed=seed)
        name = f"MPC H={horizon} N={n_iters}"
        runs.append((s.numpy(), a.numpy().reshape(-1), ret, name, "tab:blue"))
    for model, ckpt, color in [("bc", bc_ckpt, "tab:orange"), ("dagger", dagger_ckpt, "tab:green")]:
        if model in models:
            s, a, ret = rollout_il(load_policy(ckpt), seed)
            name = f"{'BC' if model == 'bc' else 'DAgger'} {os.path.splitext(os.path.basename(ckpt))[0]}"
            runs.append((s, a, ret, name, color))

    labels = [
        r"$x$ [m]",
        r"$\theta$ [rad]",
        r"$\dot x$ [m/s]",
        r"$\dot\theta$ [rad/s]",
        r"action $a$",
    ]
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 11), sharex=True)
    for states, actions, ret, name, color in runs:
        if wrap:
            states[:, 1] = (states[:, 1] + np.pi) % (2 * np.pi) - np.pi
        t = np.arange(len(actions)) * DT
        label = f"{name} (return={ret:.1f}, T={len(actions)})"
        for i in range(4):
            axes[i].plot(t, states[:, i], color=color, label=label)
        axes[4].plot(t, actions, color=color, label=label)
        print(f"{name}: return={ret:.1f} steps={len(actions)}")

    for ax, ylabel in zip(axes, labels):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    for y in (-X_LIMIT, X_LIMIT):
        axes[0].axhline(y, color="gray", ls="--", lw=0.8)
    for y in [0.0] if wrap else [0.0, np.pi, 2 * np.pi, -np.pi, -2 * np.pi]:
        axes[1].axhline(y, color="gray", ls=":", lw=0.8)
    axes[4].set_ylim(-1.1, 1.1)
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(0, MAX_STEPS * DT)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"{' vs '.join(run[3] for run in runs)}, seed={seed}")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")
    return out


def wrap_theta(theta: np.ndarray) -> np.ndarray:
    """Map angle to (-pi, pi] so spinning trajectories land in a fixed phase portrait."""
    return np.arctan2(np.sin(theta), np.cos(theta))


def plot_state_coverage(
    batches: list[tuple[str, np.ndarray]], path: str, gridsize: int = 35
) -> str:
    """Plot how training-state coverage grows across DAgger rounds.

    `batches` is [("demos", states), ("round 1", states), ...] with states shaped (N, 4)
    as [x, theta, x_dot, theta_dot]. Each column is the *cumulative* dataset after that
    batch; top row is the (theta, theta_dot) phase portrait, bottom row is (x, theta).
    """
    n = len(batches)
    fig, axes = plt.subplots(
        2, n, figsize=(3.2 * n, 6.2), sharex="row", sharey="row", squeeze=False
    )

    # Shared axis limits from the full aggregated set so panels are comparable.
    all_states = np.concatenate([s for _, s in batches], axis=0)
    thdot_lim = float(np.percentile(np.abs(all_states[:, 3]), 99) * 1.05) or 1.0
    x_lim = max(float(np.percentile(np.abs(all_states[:, 0]), 99) * 1.05), X_LIMIT)
    extent_phase = [-np.pi, np.pi, -thdot_lim, thdot_lim]
    extent_cart = [-x_lim, x_lim, -np.pi, np.pi]

    for col in range(n):
        label = batches[col][0]
        cum = np.concatenate([s for _, s in batches[: col + 1]], axis=0)
        th = wrap_theta(cum[:, 1])
        ax_phase, ax_cart = axes[0, col], axes[1, col]
        ax_phase.hexbin(
            th,
            cum[:, 3],
            gridsize=gridsize,
            extent=extent_phase,
            cmap="viridis",
            mincnt=1,
            linewidths=0.0,
        )
        ax_cart.hexbin(
            cum[:, 0],
            th,
            gridsize=gridsize,
            extent=extent_cart,
            cmap="viridis",
            mincnt=1,
            linewidths=0.0,
        )

        # Mark upright (theta = 0) for reading the plots.
        for ax in (ax_phase, ax_cart):
            ax.axhline(0.0, color="w", lw=0.6, alpha=0.5)
            ax.axvline(0.0, color="w", lw=0.6, alpha=0.5)
        ax_phase.set_title(f"{label}\n(n={len(cum):,})", fontsize=10)
        ax_phase.set_xlim(extent_phase[:2])
        ax_phase.set_ylim(extent_phase[2:])
        ax_cart.set_xlim(extent_cart[:2])
        ax_cart.set_ylim(extent_cart[2:])
        ax_phase.set_xlabel(r"$\theta$ (wrapped)")
        ax_cart.set_xlabel("x")
    axes[0, 0].set_ylabel(r"$\dot{\theta}$")
    axes[1, 0].set_ylabel(r"$\theta$ (wrapped)")

    fig.suptitle("DAgger training-state coverage (cumulative)", fontsize=12, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["mpc", "bc", "dagger"],
        default=["mpc", "bc"],
        help="which policies to plot, e.g. --models mpc, --models bc dagger",
    )
    parser.add_argument("--bc-ckpt", type=str, default="ckpt/bc.pt", help="BC policy checkpoint")
    parser.add_argument(
        "--dagger-ckpt", type=str, default="ckpt/dagger.pt", help="DAgger policy checkpoint"
    )
    parser.add_argument("--horizon", type=int, default=MPCConfig.horizon)
    parser.add_argument("--n-iters", type=int, default=MPCConfig.n_iters)
    parser.add_argument(
        "--seed", type=int, default=10_000, help="env reset seed (10000 = first IL eval seed)"
    )
    parser.add_argument("--out", type=str, default="videos/visualize.png")
    parser.add_argument("--wrap", action="store_true", help="wrap theta to [-pi, pi] (0 = upright)")
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=0,
        help="if > 0, also print a mean ± std table of --models over this many episodes",
    )
    parser.add_argument(
        "--metrics-out", type=str, default=None, help="csv path for the --eval-episodes table"
    )
    parser.add_argument(
        "--dagger-history",
        nargs="+",
        default=None,
        help="only plot DAgger return / upright vs round from these dagger.py --save-history files",
    )
    parser.add_argument("--curve-out", type=str, default="videos/dagger_curve.png")
    args = parser.parse_args()
    if args.dagger_history:
        plot_dagger_curve(
            {os.path.splitext(os.path.basename(p))[0]: p for p in args.dagger_history},
            args.curve_out,
        )
    else:
        main(
            args.models,
            args.horizon,
            args.n_iters,
            args.bc_ckpt,
            args.dagger_ckpt,
            args.seed,
            args.out,
            args.wrap,
        )
        if args.eval_episodes > 0:
            evaluate_methods(
                args.models,
                args.horizon,
                args.n_iters,
                args.bc_ckpt,
                args.dagger_ckpt,
                args.eval_episodes,
                args.seed,
                args.metrics_out,
            )
