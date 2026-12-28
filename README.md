# Cart-Pole Swing-Up: From Planning to Pixels

Can a policy that sees only three grayscale frames swing a hanging pole upright and keep it balanced? This PyTorch project trains a CNN to imitate a planner that observes the full state and knows the dynamics.

**Dataset aggregation (DAgger) achieved 2.67× the return of behavior cloning (BC)** and took about **one tenth of the planner’s time per action**. The planner still kept the pole upright for much longer: 86.20% of the episode versus 38.65%.

![Six poses and the horizontal force over the first two seconds of an MPC demonstration](docs/mpc-swingup.svg)

The model predictive controller (MPC) reverses the cart to build momentum. In this demonstration (seed 0), the pole enters the upright band at 1.40 s and stays there for the remaining 8.60 s.

## Reproduce the experiment

From the repository root, use Python 3.10+ and Bash on macOS or Linux. A CPU is sufficient. The pixel policies use CUDA or Apple MPS when available. [The simulator](env.py) runs directly in PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_experiments.sh
```

[The full runner](run_experiments.sh) uses `.venv/bin/python`, selects the expert, trains the pixel policies, evaluates them on new starts, and runs all three PPO variants. It writes figures and CSVs to `videos/`, demonstrations to `data/`, weights to `ckpt/` and progress to `logs/`. To **resume** after an interruption, keep those directories and run `bash run_experiments.sh --resume`. A normal launch starts over.

<details>
<summary>Try a single swing-up or replay the final comparison</summary>

For a quick check without training, run this after setup. The first call to `torch.compile` takes extra time. On macOS the full runner automatically selects the 26.5 SDK when installed; the snippet does the same.

```bash
sdk=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
if [ -d "$sdk" ]; then export SDKROOT="$sdk"; fi
python mpc.py --seed 0 --horizon 30 --n-iters 40 --save-gif videos/mpc.gif
```

After a full run, use the selected settings to replay the comparison without retraining:

```bash
source logs/best_mpc.env
source logs/best_dagger.env
python visualize.py --models mpc bc dagger --horizon "$H" --n-iters "$N" \
  --bc-ckpt ckpt/bc.pt --dagger-ckpt "ckpt/dagger_b${B}_r${K}.pt" \
  --seed 20000 --eval-episodes 10 --wrap \
  --out videos/replay.png --metrics-out videos/replay.csv
```

[The notebook](colab.ipynb) and [the shorter Python pipeline](run_all_methods.py) are alternatives for exploration. Their selection and training defaults differ from the full benchmark.

</details>

## Results on unseen initial states

Each row shows **mean ± standard deviation over the same 10 starts** (seeds 20000–20009). Each learned policy was trained once with seed 0. The spread measures variation across starts, not across independently trained models.

| Controller | Return ↑ | Upright ↑ | Steps ↑ | ms/action ↓ |
|:--|--:|--:|--:|--:|
| MPC | 179.56 ± 0.16 | 86.20 ± 0.33% | 200.0 ± 0.0 | 5.156 ± 0.029 |
| BC | 49.91 ± 23.93 | 6.60 ± 2.62% | 113.3 ± 47.5 | 0.520 ± 0.013 |
| **DAgger** | 133.29 ± 15.58 | 38.65 ± 10.55% | 193.4 ± 13.8 | 0.512 ± 0.004 |
| BC → PPO (clip) | 55.86 ± 18.78 | 4.15 ± 4.05% | 153.3 ± 42.8 | 0.509 ± 0.003 |
| BC → PPO (KL) | 42.58 ± 12.84 | 4.25 ± 1.23% | 109.3 ± 25.7 | 0.511 ± 0.006 |
| DAgger → PPO (clip) | 59.15 ± 30.18 | 7.40 ± 6.92% | 156.1 ± 52.8 | 0.510 ± 0.003 |

[Control metrics](docs/results/final_metrics.csv) · [PPO metrics](docs/results/ppo_metrics.csv) · [Trajectory comparison](docs/results/final_comparison.png) · [PPO vs. MPC](docs/results/ppo_vs_mpc.png)

**Staying on the track was easier than balancing.** DAgger averaged 193.4 of 200 steps, but only 77.3 steps upright. On [seed 20001](docs/results/comparison_seed20001.png), BC left the track after 50 steps, DAgger lasted 156 and MPC completed all 200. Upright fraction counts steps with $\cos\theta > 0.95$ and always divides by 200. An early exit earns no further upright time.

**Timing.** [The evaluator](visualize.py) warms up each controller before timing. Pixel-policy latency includes frame stacking and device transfers but excludes rendering and simulation. The table uses the MPC timing from the main comparison; the separate PPO evaluation timed MPC again. Hardware: Apple M5 Max, CPU for MPC and MPS for neural networks, Python 3.12.15 and PyTorch 2.16.0.

## How the models were selected

The runner ranked each grid by mean return on **five validation starts** (seeds 10000–10004). The outlined cells won. None of these starts was used for the final table.

![Mean validation return for all nine MPC and nine DAgger settings, with the selected settings outlined](docs/results/sweeps.svg)

### Planning horizon and optimization budget

With 40 Adam updates, increasing the horizon from 20 to 25 steps raised return from **26.37 to 179.26**. Extending it to 30 steps added only 0.34 return at a cost of 0.31 ms/action. The 30-step planner won, but with only 20 updates its return fell to 41.05. A longer plan helped only when the optimizer could make use of it.

[MPC sweep](docs/results/mpc_sweep.csv) · [Five initial positions and angles](docs/results/mpc_initial_states.png)

### Learning from demonstrations and corrections

[Collection](collect.py) yielded 150 full episodes and **30,000 labeled frames**. Over 30 epochs, BC training MSE fell from 0.0919 to 0.0064. The final policy still averaged just 113.3 steps on unseen starts. Matching actions on expert trajectories did not guarantee recovery after a mistake.

[DAgger](dagger.py) trained its own 30-epoch BC initialization, then added 10 episodes and trained for 10 more epochs per round. **β = 0.5, eight rounds** gave the highest validation return (143.83). At eight rounds, β = 0.8 spent slightly more time upright (44.8% vs. 42.3%) but had more variable returns (SD 50.08 vs. 10.65). The comparison with BC includes extra labels and training, so it does not isolate the effect of mixing alone.

![Validation return and upright fraction by DAgger round, starting with BC at round zero](docs/results/dagger_curve_r8.png)

[BC loss](docs/results/bc_loss.png) · [DAgger sweep](docs/results/dagger_sweep.csv) · [Training-state coverage](docs/results/dagger_b0.5_r8_coverage.png)

### Did reward-based fine-tuning help?

Each proximal policy optimization (PPO) run used 100,000 environment steps. The table reports **final** policies, not the best intermediate checkpoints. Clipped PPO raised BC’s held-out return from 49.91 to 55.86 but reduced upright time. Starting from DAgger, it cut return from 133.29 to 59.15. None of the PPO variants beat the unmodified DAgger policy in this run.

The [DAgger-initialized training log](docs/results/ppo_dagger.csv) shows when performance dropped. On the five validation starts, return fell from 143.83 to 11.45 in the first 10,240 steps and recovered only to 57.99 by the end.

[Learning curves](docs/results/ppo_learning_curves.png) · [BC + clip](docs/results/ppo_clip.csv) · [BC + adaptive KL](docs/results/ppo_kl.csv) · [DAgger + clip](docs/results/ppo_dagger.csv)

## How the controllers work

### Dynamics and reward

The pole starts near $\theta=\pi$ (hanging down). Every 50 ms the cart receives a horizontal force $F_t=10a_t$ newtons, with $a_t\in[-1,1]$. The simulator advances $s_t=(x,\theta,\dot{x},\dot{\theta})$ using semi-implicit Euler integration. An episode ends after 200 steps or when the cart moves more than 2.5 m from center.

$$
r(s_t,a_t)=\frac{1+\cos\theta_t}{2}-0.01x_t^2-0.001\dot{\theta}_t^2-0.001a_t^2
$$

The first term rewards height. The penalties favor a centered cart, low angular speed and small forces. A stationary pole at the bottom earns almost nothing, but moving away from the center can cost reward before the pole rises.

### MPC: differentiate through the simulator

[mpc.py](mpc.py) optimizes a sequence of actions, not the parameters of a network. It evaluates each reward **before** the corresponding dynamics step:

$$
\max_{A\in[-1,1]^H} \sum_{k=0}^{H-1} r(\hat{s}_k,a_k),
\qquad \hat{s}_0=s_t,\quad \hat{s}_{k+1}=f(\hat{s}_k,a_k).
$$

PyTorch backpropagates through the rollout. Adam minimizes the negative return, and each update is clipped to the action bounds. The controller executes only the first action, shifts the plan left and repeats its last action to initialize the next solve. A short horizon can miss the payoff from building momentum, even with exact dynamics.

### BC: predict the expert's action from images

[il.py](il.py) stacks three consecutive 84 × 84 grayscale frames so the network can infer motion. At reset, the first frame fills missing history. A three-layer CNN produces 128 features; an MLP with a `tanh` output predicts a bounded action. Adam minimizes the mean squared error against MPC labels:

$$
\mathcal{L}_{BC}(\phi)=\frac{1}{N}\sum_{i=1}^{N}\left(\pi_\phi(o_i)-a_i^E\right)^2.
$$

The network never sees the true state. One mistimed push changes the next images, so the policy must act on inputs that may be rare in the demonstrations.

### DAgger: label the states the learner visits

In round $k$ (starting at 1), the expert acts with probability $\beta^k$ at each step. Otherwise the learner acts. **MPC always supplies the training label**, even when the learner controls the cart.

$$
D_k=D_{k-1}\cup\{(o_t,\pi_E(s_t))\}_{t=0}^{T-1}.
$$

The policy continues training on the entire aggregated dataset. With $\beta=0.5$, expert intervention drops from 50% to 25% to 12.5%. With $\beta=0$, the learner acts throughout and the expert can label recorded states afterward. Deployment requires only the CNN in either case.

### PPO: optimize reward instead of matching labels

The optional actor–critic shares the visual encoder. It samples Gaussian actions before applying `tanh`, estimates advantages with generalized advantage estimation (GAE), and limits the incentive for large policy changes using a clipped probability ratio or an adaptive KL penalty (`--method kl`). Unlike imitation learning, PPO can reward an action that differs from the expert's if it leads to a better return.
