"""Pixel PPO initialized from BC (or a compatible DAgger policy).

    python il.py --save bc.pt
    python ppo.py --bc-checkpoint bc.pt --save ppo.pt --log ppo.csv

Alternatively, omit --bc-checkpoint to train BC on --data first. Deterministic
inference uses the same CNN/tanh action head as il.py. Training samples a
Gaussian before tanh, retaining the unsquashed sample for PPO log probabilities.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

from collect import to_gray
from env import X_LIMIT, CartPoleSwingUp
from il import DEVICE, N_STACK, Encoder, action_head, evaluate, fit, stack_index


class ActorCritic(nn.Module):
    """Shared pixel encoder, BC-compatible actor, and scalar value head."""

    def __init__(self, init_std: float = float(np.exp(-1))):
        super().__init__()
        self.actor = nn.Sequential(Encoder(), action_head())
        self.value_head = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((1,), float(np.log(init_std))))

    def forward(self, obs):
        """Deterministic action; compatible with il.rollout/evaluate."""
        return self.actor(obs)

    def distribution_value(self, obs):
        features = self.actor[0](obs)
        mean = self.actor[1][:-1](features)
        return Normal(mean, self.log_std.exp()), self.value_head(features).squeeze(-1)

    def action_value(self, obs, raw_action=None):
        distribution, value = self.distribution_value(obs)
        if raw_action is None:
            raw_action = distribution.sample()
        action = torch.tanh(raw_action)
        # Stable log(1 - tanh(u)^2), including saturated actions.
        log_jacobian = 2 * (np.log(2.0) - raw_action - F.softplus(-2 * raw_action))
        log_prob = (distribution.log_prob(raw_action) - log_jacobian).sum(-1)
        return action, raw_action, log_prob, value


def compute_gae(
    rewards, values, next_values, terminated, episode_ends, gamma=0.99, gae_lambda=0.95
):
    """GAE for one rollout. Time limits bootstrap but stop the advantage trace.

    All inputs have shape (T,). next_values refer to the actual next observation,
    before any reset. Rollout boundaries also stop the trace.
    """
    advantages = torch.zeros_like(rewards)
    trace = torch.zeros((), device=rewards.device)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]) * next_values[t] - values[t]
        trace = delta + gamma * gae_lambda * (~episode_ends[t]) * trace
        advantages[t] = trace
    returns = advantages + values
    return advantages, returns


class RolloutCollector:
    """Keep episode state across PPO updates; observations contain pixels only."""

    def __init__(self, device, seed):
        self.device, self.seed = device, seed
        self.env = CartPoleSwingUp(image_size=84)
        self.reset()

    def reset(self):
        self.env.reset(seed=self.seed)
        self.seed += 1
        self.frames = deque([to_gray(self.env.render())] * N_STACK, maxlen=N_STACK)

    def observation(self):
        return torch.as_tensor(np.stack(self.frames), device=self.device)

    @torch.no_grad()
    def collect(self, policy, steps, gamma=0.99, gae_lambda=0.95):
        observations, raw_actions, log_probs, rewards = [], [], [], []
        values, next_values, terminated, ends = [], [], [], []
        for _ in range(steps):
            obs = self.observation()
            action, raw, log_prob, value = policy.action_value(obs[None])
            state, reward, done = self.env.step(action[0].cpu())
            self.frames.append(to_gray(self.env.render()))
            _, next_value = policy.distribution_value(self.observation()[None])
            observations.append(obs)
            raw_actions.append(raw[0])
            log_probs.append(log_prob[0])
            rewards.append(reward)
            values.append(value[0])
            next_values.append(next_value[0])
            # env.step merges physical termination and the time limit.
            terminated.append(abs(float(state[0])) > X_LIMIT)
            ends.append(done)
            if done:
                self.reset()
        tensor = lambda x, dtype: torch.tensor(x, device=self.device, dtype=dtype)
        values = torch.stack(values)
        advantages, returns = compute_gae(
            tensor(rewards, torch.float32),
            values,
            torch.stack(next_values),
            tensor(terminated, torch.bool),
            tensor(ends, torch.bool),
            gamma,
            gae_lambda,
        )
        return dict(
            obs=torch.stack(observations),
            raw_actions=torch.stack(raw_actions),
            log_probs=torch.stack(log_probs),
            advantages=advantages,
            returns=returns,
        )


def clipped_loss(log_probs, old_log_probs, advantages, values, returns, clip=0.2):
    """PPO clipped policy loss and ordinary squared-error value loss."""
    ratio = (log_probs - old_log_probs).exp()
    surrogate = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    policy_loss = -torch.minimum(surrogate, clipped).mean()
    value_loss = 0.5 * (values - returns).square().mean()
    return policy_loss, value_loss


def update(
    policy, optimizer, batch, epochs=4, batch_size=64, clip=0.2, value_coef=0.5, max_grad_norm=0.5
):
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals = np.zeros(2)
    n_batches = 0
    for _ in range(epochs):
        for indices in torch.randperm(len(advantages), device=advantages.device).split(batch_size):
            _, _, log_probs, values = policy.action_value(
                batch["obs"][indices], batch["raw_actions"][indices]
            )
            policy_loss, value_loss = clipped_loss(
                log_probs,
                batch["log_probs"][indices],
                advantages[indices],
                values,
                batch["returns"][indices],
                clip,
            )
            loss = policy_loss + value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            totals += [policy_loss.item(), value_loss.item()]
            n_batches += 1
    return totals / n_batches


def kl_penalty_loss(distribution, old_distribution, raw_actions, advantages, values, returns, beta):
    """PPO's unclipped surrogate minus beta * KL(old || new), expressed as a loss."""
    # The same tanh transform is applied to both policies, so its Jacobian
    # cancels in the likelihood ratio and KL equals that of the base Gaussians.
    log_ratio = (distribution.log_prob(raw_actions) - old_distribution.log_prob(raw_actions)).sum(
        -1
    )
    divergence = kl_divergence(old_distribution, distribution).sum(-1)
    policy_loss = -(log_ratio.exp() * advantages).mean() + beta * divergence.mean()
    value_loss = 0.5 * (values - returns).square().mean()
    return policy_loss, value_loss


def adapt_kl_beta(beta, divergence, target_kl):
    """Section 4 of Schulman et al. (2017); applies to the NEXT rollout update."""
    if divergence < target_kl / 1.5:
        beta /= 2
    elif divergence > target_kl * 1.5:
        beta *= 2
    return beta


def update_kl(
    policy, optimizer, batch, beta, epochs=4, batch_size=64, value_coef=0.5, max_grad_norm=0.5
):
    """Freeze the rollout policy, optimize the penalized objective, then measure KL.

    beta stays fixed throughout this update. The caller adapts it once using
    the post-update mean KL over ALL rollout observations (not a minibatch).
    """
    with torch.no_grad():
        old_distribution, _ = policy.distribution_value(batch["obs"])
        old_mean = old_distribution.loc.detach()
        old_std = old_distribution.scale.detach()
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals, n_batches = np.zeros(2), 0
    for _ in range(epochs):
        for indices in torch.randperm(len(advantages), device=advantages.device).split(batch_size):
            distribution, values = policy.distribution_value(batch["obs"][indices])
            old = Normal(old_mean[indices], old_std[indices])
            policy_loss, value_loss = kl_penalty_loss(
                distribution,
                old,
                batch["raw_actions"][indices],
                advantages[indices],
                values,
                batch["returns"][indices],
                beta,
            )
            optimizer.zero_grad()
            (policy_loss + value_coef * value_loss).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            totals += [policy_loss.item(), value_loss.item()]
            n_batches += 1
    with torch.no_grad():
        distribution, _ = policy.distribution_value(batch["obs"])
        divergence = kl_divergence(Normal(old_mean, old_std), distribution).sum(-1).mean().item()
    return totals / n_batches, divergence


def initialize_bc(policy, args):
    if args.bc_checkpoint:
        policy.actor.load_state_dict(
            torch.load(args.bc_checkpoint, map_location=DEVICE, weights_only=True)
        )
        return
    with np.load(args.data) as data:
        n_eps, length = data["actions"].shape[:2]
        frames = torch.as_tensor(data["frames"].reshape(-1, 84, 84), device=DEVICE)
        indices = torch.as_tensor(stack_index(n_eps, length), device=DEVICE)
        actions = torch.as_tensor(data["actions"].reshape(-1, 1), device=DEVICE)
    fit(
        policy.actor,
        policy.actor.parameters(),
        frames,
        indices,
        actions,
        args.bc_epochs,
        args.bc_lr,
        on_epoch=lambda epoch, loss: print(f"[bc] epoch={epoch} mse={loss:.5f}", flush=True),
    )


def make_optimizer(policy, lr=3e-5, critic_lr=None, freeze_encoder=False):
    """Optional tuning controls; defaults retain the original trainable parameters/rate."""
    policy.actor[0].requires_grad_(not freeze_encoder)
    actor_params = [p for p in policy.actor.parameters() if p.requires_grad]
    return torch.optim.Adam(
        [
            {"params": actor_params + [policy.log_std], "lr": lr},
            {
                "params": policy.value_head.parameters(),
                "lr": lr if critic_lr is None else critic_lr,
            },
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-checkpoint", help="actor state_dict from il.py or dagger.py")
    parser.add_argument("--data", default="data/mpc_demos.npz")
    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--total-steps", type=int, default=100_000)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument(
        "--critic-lr", type=float, default=None, help="value-head learning rate (default: --lr)"
    )
    parser.add_argument(
        "--init-std", type=float, default=float(np.exp(-1)), help="initial Gaussian std before tanh"
    )
    parser.add_argument(
        "--freeze-encoder", action="store_true", help="keep the pretrained CNN fixed during PPO"
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--method", choices=["clip", "kl"], default="clip")
    parser.add_argument(
        "--target-kl", type=float, default=0.01, help="target mean KL per update for --method kl"
    )
    parser.add_argument(
        "--kl-beta", type=float, default=1.0, help="initial adaptive KL penalty coefficient"
    )
    parser.add_argument(
        "--eval-every", type=int, default=10, help="PPO updates between evaluations"
    )
    parser.add_argument("--n-eval", type=int, default=5)
    parser.add_argument("--eval-seed", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save", help="final PPO checkpoint (actor, critic, exploration parameters)"
    )
    parser.add_argument(
        "--save-actor", help="final actor state_dict, compatible with il.py/dagger.py"
    )
    parser.add_argument("--log", help="CSV of deterministic evaluations and PPO losses")
    args = parser.parse_args(argv)
    for name in ("total_steps", "rollout_steps", "epochs", "batch_size", "eval_every", "n_eval"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not args.bc_checkpoint and args.bc_epochs <= 0:
        parser.error("--bc-epochs must be positive when no BC checkpoint is supplied")
    if args.init_std <= 0 or args.lr <= 0 or (args.critic_lr is not None and args.critic_lr <= 0):
        parser.error("standard deviation and learning rates must be positive")
    if args.target_kl <= 0 or args.kl_beta <= 0:
        parser.error("--target-kl and --kl-beta must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    policy = ActorCritic(init_std=args.init_std).to(DEVICE)
    initialize_bc(policy, args)
    optimizer = make_optimizer(policy, args.lr, args.critic_lr, args.freeze_encoder)
    collector = RolloutCollector(DEVICE, args.seed)
    rows = []

    def log(
        steps,
        policy_loss=float("nan"),
        value_loss=float("nan"),
        mean_kl=0.0,
        beta_used=None,
        beta_next=None,
    ):
        ret, length, upright = evaluate(policy, args.n_eval, args.eval_seed)
        row = dict(
            steps=steps,
            eval_return=ret,
            episode_length=length,
            upright=upright,
            policy_loss=policy_loss,
            value_loss=value_loss,
        )
        if args.method == "kl":
            row.update(
                mean_kl=mean_kl, beta_used=beta_used, beta_next=beta_next, target_kl=args.target_kl
            )
        rows.append(row)
        print(
            f"[ppo] steps={steps} return={ret:.2f} length={length:.1f} "
            f"upright={upright:.3f} policy_loss={policy_loss:.5f} value_loss={value_loss:.5f}",
            flush=True,
        )
        if args.method == "kl":
            print(
                f"[kl] mean_kl={mean_kl:.6f} beta_used={beta_used} beta_next={beta_next}",
                flush=True,
            )
        if args.log:
            Path(args.log).parent.mkdir(parents=True, exist_ok=True)
            with open(args.log, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)

    beta = args.kl_beta
    log(0, beta_used=beta, beta_next=beta)
    steps, iteration = 0, 0
    while steps < args.total_steps:
        count = min(args.rollout_steps, args.total_steps - steps)
        batch = collector.collect(policy, count, args.gamma, args.gae_lambda)
        if args.method == "clip":
            losses = update(policy, optimizer, batch, args.epochs, args.batch_size, args.clip)
            mean_kl, beta_used = 0.0, None
        else:
            beta_used = beta
            losses, mean_kl = update_kl(
                policy, optimizer, batch, beta, args.epochs, args.batch_size
            )
            beta = adapt_kl_beta(beta, mean_kl, args.target_kl)
        steps += count
        iteration += 1
        if iteration % args.eval_every == 0 or steps == args.total_steps:
            log(steps, *losses, mean_kl=mean_kl, beta_used=beta_used, beta_next=beta)
    for path, state in (
        (args.save, policy.state_dict()),
        (args.save_actor, policy.actor.state_dict()),
    ):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, path)


if __name__ == "__main__":
    main()
