"""DAgger from pixels: roll out the learner, label visited states with MPC, aggregate, retrain.

Starts from the same MPC demo set as behavior cloning, then repeatedly:
  1. roll out the current pixel policy (optionally mixed with the expert via --beta)
  2. query FOMPC for an expert action at every visited state
  3. append those (frame stack, expert action) pairs to the dataset
  4. train the policy on the aggregated data

When --beta is 0 (default), learner rollouts and MPC labeling are split so labeling can
use multiple workers, matching collect.py.

Coverage of the growing training set can be plotted with --save-coverage (θ–θ̇ and x–θ).

    python dagger.py
    python dagger.py --horizon 30 --n-iters 40
    python dagger.py --rounds 5 --episodes-per-round 10 --bc-epochs 20 --epochs 10 --workers 8
    python dagger.py --save-coverage video/dagger_coverage.png
    python dagger.py --save-history ckpt/dagger_history.json   # plot with visualize.py --dagger-history

Student code goes here. Complete the sections marked TODO 4 and TODO 5. Do not
change function names, argument lists, or return types.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial
from multiprocessing import get_context

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn

from collect import to_gray
from env import DT, MAX_STEPS, X_LIMIT, CartPoleSwingUp
from il import DEVICE, N_STACK, Encoder, action_head, evaluate, fit, rollout
from mpc import FOMPC, MPCConfig
from visualize import evaluate_episodes


def stack_index_ragged(lengths: list[int]) -> np.ndarray:
    """Like il.stack_index, but episodes may have different lengths (early terminations)."""
    rows, offset = [], 0
    for T in lengths:
        t = np.arange(T)
        offsets = np.stack([np.maximum(t - k, 0) for k in reversed(range(N_STACK))], axis=-1)
        rows.append(offset + offsets)
        offset += T
    return np.concatenate(rows, axis=0)


@torch.no_grad()
def learner_rollout(policy, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Roll out the pixel policy. Returns gray frames (T, 84, 84), states (T, 4), return."""
    env = CartPoleSwingUp(image_size=84)
    state, done, total = env.reset(seed=seed), False, 0.0
    img = env.render()
    buf, frames, states = [to_gray(img)] * N_STACK, [], []
    while not done:
        frames.append(buf[-1])
        states.append(state)
        obs = torch.as_tensor(np.stack(buf[-N_STACK:]))[None].to(DEVICE)
        state, r, done = env.step(policy(obs)[0].cpu())
        total += r
        buf.append(to_gray(env.render()))
    return np.stack(frames), torch.stack(states).numpy(), total


def label_states(states: np.ndarray, mpc_cfg: MPCConfig = MPCConfig()) -> np.ndarray:
    """Label a state trajectory with FOMPC(mpc_cfg). Safe to call inside a Pool worker."""
    torch.set_num_threads(1)
    mpc = FOMPC(mpc_cfg)
    actions = [mpc.act(s).detach().cpu().numpy().reshape(1) for s in torch.as_tensor(states)]
    return np.stack(actions, axis=0)  # (T, 1)


def dagger_episode(policy, seed: int, beta: float,
                   mpc_cfg: MPCConfig = MPCConfig()) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    TODO 4
    One mixed DAgger episode: query the MPC expert at visited states, optionally mix which
    policy executes, and always store expert action labels.
      1. Query the expert for the action at the current state and record the expert label
         (and the state). Labels are always expert actions, even when the learner executes.
         Store each label as a numpy array of shape (1,) so the stacked labels are (T, 1).
      2. Execute the expert with probability `beta`, otherwise the learner.
      3. Step the environment with the chosen action and update the frame buffer / return.

    Parameter policy: pixel policy, (B, 3, 84, 84) -> (B, 1) actions in [-1, 1]
    Parameter seed: env reset seed
    Parameter beta: probability of executing the expert action this step
    Parameter mpc_cfg: MPC expert settings (horizon, n_iters, ...)

    Returns: gray frames (T, 84, 84), expert actions (T, 1), states (T, 4), episode return
    """
    env = CartPoleSwingUp(image_size=84)
    expert = FOMPC(mpc_cfg)
    state, done, total = env.reset(seed=seed), False, 0.0
    img = env.render()
    buf, frames, actions, states = [to_gray(img)] * N_STACK, [], [], []
    while not done:
        frames.append(buf[-1])
        # TODO 4: implement one DAgger step (expert label, choose action, env step).
        states.append(state)
        expert_action = expert.act(state)
        actions.append(expert_action.detach().cpu().numpy().reshape(1))

        if np.random.rand() < beta:
            action = expert_action
        else:
            obs = torch.as_tensor(np.stack(buf[-N_STACK:]))[None].to(DEVICE)
            with torch.no_grad():
                action = policy(obs)[0].cpu()
        state, r, done = env.step(action)
        total += r
        buf.append(to_gray(env.render()))
        # END TODO 4
    return np.stack(frames), np.stack(actions, axis=0), torch.stack(states).numpy(), total


def collect_round(policy, seeds: list[int], beta: float, workers: int,
                  mpc_cfg: MPCConfig = MPCConfig()):
    """Collect one DAgger round with FOMPC(mpc_cfg) as the expert.
    Returns frames, expert actions, states, and exec returns."""
    if beta == 0.0:
        # Fast learner rollouts on the main process, then parallel MPC labeling.
        rollouts = [learner_rollout(policy, s) for s in seeds]
        state_list = [states for _, states, _ in rollouts]
        if workers > 1:
            with get_context("spawn").Pool(workers) as pool:
                action_list = pool.map(partial(label_states, mpc_cfg=mpc_cfg), state_list)
        else:
            action_list = [label_states(s, mpc_cfg) for s in state_list]
        frame_list = [frames for frames, _, _ in rollouts]
        returns = [total for _, _, total in rollouts]
        return frame_list, action_list, state_list, returns

    frame_list, action_list, state_list, returns = [], [], [], []
    for s in seeds:
        frames, actions, states, total = dagger_episode(policy, s, beta, mpc_cfg)
        frame_list.append(frames)
        action_list.append(actions)
        state_list.append(states)
        returns.append(total)
    return frame_list, action_list, state_list, returns


def tensors_from_dataset(frame_eps: list[np.ndarray], action_eps: list[np.ndarray]):
    """Flatten variable-length episodes into the (frames, idx, actions) tensors used by fit()."""
    lengths = [len(f) for f in frame_eps]
    frames = torch.as_tensor(np.concatenate(frame_eps, axis=0)).to(DEVICE)  # (N, 84, 84) uint8
    idx = torch.as_tensor(stack_index_ragged(lengths))
    actions = torch.as_tensor(np.concatenate(action_eps, axis=0)).reshape(-1, 1).to(DEVICE)
    return frames, idx, actions, lengths


def _wrap_theta(theta: np.ndarray) -> np.ndarray:
    """Map angle to (-π, π] so spinning trajectories land in a fixed phase portrait."""
    return np.arctan2(np.sin(theta), np.cos(theta))


def plot_state_coverage(batches: list[tuple[str, np.ndarray, float]], path: str, gridsize: int = 35):
    """Plot how training-state coverage grows across DAgger rounds.

    `batches` is [("demos", states, mean_return), ("round 1", states, mean_return), ...]
    with states shaped (N, 4) as [x, theta, x_dot, theta_dot]. `mean_return` is the mean
    episode reward of that batch (MPC demos, or learner exec return for a DAgger round).
    Each column is the *cumulative* dataset after that batch; top row is the (θ, θ̇) phase
    portrait, bottom row is (x, θ). Column titles show mean episode reward at the top.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(batches)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.2), sharex="row", sharey="row",
                             squeeze=False)

    # Shared axis limits from the full aggregated set so panels are comparable.
    all_states = np.concatenate([s for _, s, _ in batches], axis=0)
    thdot_lim = float(np.percentile(np.abs(all_states[:, 3]), 99) * 1.05) or 1.0
    x_lim = max(float(np.percentile(np.abs(all_states[:, 0]), 99) * 1.05), X_LIMIT)
    extent_phase = [-np.pi, np.pi, -thdot_lim, thdot_lim]
    extent_cart = [-x_lim, x_lim, -np.pi, np.pi]

    cumulative = []
    for col, (label, states, mean_return) in enumerate(batches):
        cumulative.append(states)
        cum = np.concatenate(cumulative, axis=0)
        th = _wrap_theta(cum[:, 1])
        x, thdot = cum[:, 0], cum[:, 3]

        ax_phase, ax_cart = axes[0, col], axes[1, col]
        ax_phase.hexbin(th, thdot, gridsize=gridsize, extent=extent_phase,
                        cmap="viridis", mincnt=1, linewidths=0.0)
        ax_cart.hexbin(x, th, gridsize=gridsize, extent=extent_cart,
                       cmap="viridis", mincnt=1, linewidths=0.0)

        for ax in (ax_phase, ax_cart):
            ax.axhline(0.0, color="w", lw=0.6, alpha=0.5)
        ax_phase.axvline(0.0, color="w", lw=0.6, alpha=0.5)
        ax_cart.axvline(0.0, color="w", lw=0.6, alpha=0.5)

        ax_phase.set_title(f"return={mean_return:.1f}\n{label}\n(n={len(cum):,})", fontsize=10)
        ax_phase.set_xlim(extent_phase[0], extent_phase[1])
        ax_phase.set_ylim(extent_phase[2], extent_phase[3])
        ax_cart.set_xlim(extent_cart[0], extent_cart[1])
        ax_cart.set_ylim(extent_cart[2], extent_cart[3])
        ax_cart.set_xlabel("x")
        if col == 0:
            ax_phase.set_ylabel(r"$\dot{\theta}$")
            ax_cart.set_ylabel(r"$\theta$ (wrapped)")
        ax_phase.set_xlabel(r"$\theta$ (wrapped)")

    fig.suptitle("DAgger training-state coverage (cumulative)", fontsize=12, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(data: str = "data/mpc_demos.npz", horizon: int = MPCConfig.horizon,
         n_iters: int = MPCConfig.n_iters, rounds: int = 5, episodes_per_round: int = 10,
         bc_epochs: int = 20, epochs: int = 10, beta: float = 0.0, workers: int = 8,
         lr: float = 1e-3, n_eval: int = 5, save: str | None = None, save_gif: str | None = None,
         save_coverage: str | None = None, seed: int = 0, save_history: str | None = None) -> nn.Module:
    """Train a DAgger pixel policy on demos in `data` (optionally save it and a gif). Returns the policy.

    `horizon` / `n_iters` configure the FOMPC expert that labels DAgger states; use the same
    setting that collected `data` so demo and DAgger labels come from the same expert.
    After BC and after every round the policy is evaluated on `n_eval` episodes; with
    `save_history` those per-episode results are saved as json for visualize.plot_dagger_curve.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    mpc_cfg = MPCConfig(horizon=horizon, n_iters=n_iters)

    # Load each NPZ array once. Indexing demos["frames"][i] inside a comprehension
    # re-reads the full array every iteration; each slice keeps its base alive (~30 GiB).
    with np.load(data) as demos:
        n_eps = demos["actions"].shape[0]
        frames_arr, actions_arr = demos["frames"], demos["actions"]
        demo_states = demos["states"].reshape(-1, 4).astype(np.float32)
        demo_return = float(demos["returns"].mean())
    # Keep demos as a list of episodes so we can append variable-length DAgger trajectories.
    frame_eps = [frames_arr[i] for i in range(n_eps)]
    action_eps = [actions_arr[i] for i in range(n_eps)]
    frames, idx, actions, lengths = tensors_from_dataset(frame_eps, action_eps)
    print(f"init: {n_eps} demo episodes, {len(idx)} samples, "
          f"MPC return={demo_return:.1f}, expert horizon={horizon} n_iters={n_iters}, device={DEVICE}")

    # One (label, states, mean_return) batch per aggregation stage for --save-coverage.
    coverage_batches: list[tuple[str, np.ndarray, float]] = [
        ("demos", demo_states, demo_return),
    ]

    policy = nn.Sequential(Encoder(), action_head()).to(DEVICE)
    start = time.perf_counter()

    def log(tag: str):
        def _log(epoch, loss):
            ret, length, upright = evaluate(policy, n_eval)
            print(f"[{tag}] epoch={epoch:3d} mse={loss:.4f} time={time.perf_counter() - start:.0f}s "
                  f"eval_return={ret:.1f} steps={length:.0f} upright={upright:.2f}", flush=True)
        return _log

    # Per-round evaluation (round 0 = BC warm start) for visualize.plot_dagger_curve.
    history = {"beta": beta, "horizon": horizon, "n_iters": n_iters,
               "round": [], "return": [], "upright": [], "length": []}

    def record(round_i: int):
        stats = evaluate_episodes(policy, n_eval)
        history["round"].append(round_i)
        for key in ("return", "upright", "length"):
            history[key].append(stats[key].tolist())
        print(f"[eval] round={round_i} return={stats['return'].mean():.1f}±{stats['return'].std():.1f} "
              f"upright={stats['upright'].mean():.2f}±{stats['upright'].std():.2f}", flush=True)

    # Warm-start with behavior cloning on the expert demos.
    fit(policy, policy.parameters(), frames, idx, actions, bc_epochs, lr, on_epoch=log("bc"))
    record(0)

    next_seed = 1_000  # keep DAgger collection seeds away from the eval seeds in il.evaluate
    for round_i in range(1, rounds + 1):
        seeds = list(range(next_seed, next_seed + episodes_per_round))
        next_seed += episodes_per_round
        # TODO 5: one DAgger aggregation round.
        #   1. Collect labeled trajectories under the current policy with collect_round, passing
        #      `mpc_cfg` as the expert and the decayed mixing probability beta_k = beta ** round_i
        #      (0 when beta == 0, i.e. the learner always executes).
        #   2. Aggregate the new (frames, expert actions) into the dataset.
        #   3. Optionally record this round in coverage_batches for --save-coverage.
        #   4. Retrain / fine-tune the policy on the aggregated dataset.
        beta_k = beta ** round_i
        new_frames, new_actions, new_states, returns = collect_round(
            policy, seeds, beta_k, workers, mpc_cfg
        )
        frame_eps.extend(new_frames)
        action_eps.extend(new_actions)
        if save_coverage:
            coverage_batches.append(
                (f"round {round_i}", np.concatenate(new_states, axis=0), float(np.mean(returns)))
            )

        frames, idx, actions, lengths = tensors_from_dataset(frame_eps, action_eps)
        fit(policy, policy.parameters(), frames, idx, actions, epochs, lr, on_epoch=log(f"dagger {round_i}"))
        # END TODO 5

        record(round_i)  # evaluate the retrained policy (provided; keep this after your code)

    ret, length, upright = evaluate(policy, n_eval)
    print(f"final eval_return={ret:.1f} steps={length:.0f} upright={upright:.2f}")

    if save:
        torch.save(policy.state_dict(), save)
    if save_history:
        os.makedirs(os.path.dirname(save_history) or ".", exist_ok=True)
        with open(save_history, "w") as f:
            json.dump(history, f)
        print(f"saved {save_history}")
    if save_coverage:
        plot_state_coverage(coverage_batches, save_coverage)
        print(f"saved {save_coverage}")
    if save_gif:
        gif_frames = []
        rollout(policy, seed=10_000, frames=gif_frames)
        imageio.mimsave(save_gif, gif_frames, fps=round(1 / DT), loop=0)
        print(f"saved {save_gif}")
    return policy.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/mpc_demos.npz")
    parser.add_argument("--horizon", type=int, default=MPCConfig.horizon, help="MPC expert planning horizon")
    parser.add_argument("--n-iters", type=int, default=MPCConfig.n_iters, help="MPC expert gradient steps per control step")
    parser.add_argument("--rounds", type=int, default=5, help="number of DAgger aggregation rounds")
    parser.add_argument("--episodes-per-round", type=int, default=10)
    parser.add_argument("--bc-epochs", type=int, default=20, help="initial behavior-cloning epochs")
    parser.add_argument("--epochs", type=int, default=10, help="training epochs after each round")
    parser.add_argument("--beta", type=float, default=0.0,
                        help="initial expert-mix probability; decays as beta**round (0 = pure learner)")
    parser.add_argument("--workers", type=int, default=8, help="MPC labeling workers when --beta 0")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-eval", type=int, default=5)
    parser.add_argument("--save", type=str, default=None, help="path for the policy state_dict")
    parser.add_argument("--save-gif", type=str, default=None, help="gif of the final policy on the first eval seed")
    parser.add_argument("--save-coverage", type=str, default=None,
                        help="png of cumulative (θ, θ̇) / (x, θ) coverage across DAgger rounds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-history", type=str, default=None,
                        help="json of per-round eval return / upright (plot with visualize.py --dagger-history)")
    args = parser.parse_args()
    main(args.data, args.horizon, args.n_iters, args.rounds, args.episodes_per_round, args.bc_epochs,
         args.epochs, args.beta, args.workers, args.lr, args.n_eval, args.save, args.save_gif,
         args.save_coverage, args.seed, args.save_history)
