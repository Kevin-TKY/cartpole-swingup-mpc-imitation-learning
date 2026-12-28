# How the controllers work

[Overview](../README.md) · [Experiments](experiments.md) · [Reproduce](reproducing.md)

## Dynamics and reward

The pole starts near θ = π (hanging down). Every 50 ms the cart receives a horizontal force F = 10a newtons, with a between −1 and 1. [The simulator](../env.py) advances the cart position, pole angle and their velocities using semi-implicit Euler integration. An episode ends after 200 steps or when the cart moves more than 2.5 m from center.

```math
r(s_t,a_t)=\frac{1+\cos\theta_t}{2}-0.01x_t^2-0.001\dot{\theta}_t^2-0.001a_t^2
```

The first term rewards height. The penalties favor a centered cart, low angular speed and small forces. A stationary pole at the bottom earns almost nothing, but moving away from the center can cost reward before the pole rises.

## Planning through the simulator

[mpc.py](../mpc.py) optimizes a sequence of actions. It evaluates each reward **before** the corresponding dynamics step.

```math
\max_{A\in[-1,1]^H} \sum_{k=0}^{H-1} r(\hat{s}_k,a_k),
\qquad \hat{s}_0=s_t,\quad \hat{s}_{k+1}=f(\hat{s}_k,a_k).
```

![Six poses and applied forces from the first two seconds of the seed 0 demonstration](mpc-swingup.svg)

The pole enters the upright band at 1.40 s in the default seed 0 demonstration and stays there for the remaining 8.60 s. The selected plan spans 30 steps (1.5 s), with 40 Adam updates at a learning rate of 0.03 **per action**.

PyTorch backpropagates through the rollout. Adam minimizes the negative return, and each update is clipped to the action bounds. The controller executes only the first action, shifts the plan left and repeats its last action to initialize the next solve. A short horizon can miss the payoff from building momentum, even with exact dynamics.

## Behavior cloning from images

[il.py](../il.py) stacks three consecutive 84 × 84 grayscale frames so the network can infer motion. At reset, the first frame fills missing history. A three-layer CNN produces 128 features. An MLP with a `tanh` output predicts a bounded action. Adam minimizes the mean squared error against MPC labels.

```math
\mathcal{L}_{BC}(\phi)=\frac{1}{N}\sum_{i=1}^{N}\left(\pi_\phi(o_i)-a_i^E\right)^2.
```

The network never sees the true state. One mistimed push changes the next images, so the policy must act on inputs that may be rare in the demonstrations.

## DAgger and expert intervention

In [DAgger](../dagger.py) round k (starting at 1), the expert acts with probability βᵏ at each step. Otherwise the learner acts. **MPC always supplies the training label**, even when the learner controls the cart.

```math
D_k=D_{k-1}\cup\{(o_t,\pi_E(s_t))\}_{t=0}^{T-1}.
```

The policy continues training on the entire aggregated dataset. With β = 0.5, expert intervention drops from 50% to 25% to 12.5%. With β = 0, the learner acts throughout and the expert can label recorded states afterward. Deployment requires only the CNN in either case.

## Fine-tuning with PPO

The [actor–critic](../ppo.py) shares the visual encoder. It samples Gaussian actions before applying `tanh`, estimates advantages with generalized advantage estimation (GAE), and limits the incentive for large policy changes using a clipped probability ratio or an adaptive KL penalty (`--method kl`). PPO can reward an action that differs from the expert's if it leads to a better return.

The Gaussian starts with a log standard deviation of −1. The implementation stores the pre-squash sample so it can compute likelihoods even when the bounded action rounds to ±1. A track exit ends the value target. At the time limit the critic can still bootstrap from the last observation. Both events stop the advantage trace before the next reset.

Each run uses 100,000 steps in batches of up to 1,024, four passes per batch, minibatches of 64 and a learning rate of 0.00003. GAE uses a discount of 0.99 and λ = 0.95. PPO-Clip uses a clipping width of 0.2. The KL variant starts with a penalty coefficient of 1 and targets a mean KL divergence of 0.01 from the old policy to the updated policy. Above 1.5 times the target the coefficient doubles for the next update. Below the target divided by 1.5 it halves. Evaluation uses the deterministic actor.
