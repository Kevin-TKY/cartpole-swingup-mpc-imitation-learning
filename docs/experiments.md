# Experiments and limitations

[Overview](../README.md) · [Methods](methods.md) · [Reproduce](reproducing.md)

## Results on unseen initial states

Each row shows **mean ± standard deviation over the same 10 starts** (seeds 20000–20009). Each learned policy was trained once with seed 0. The spread measures variation across starts. Estimating training variability would require additional runs.

| Controller | Return ↑ | Upright ↑ | Steps ↑ | ms/action ↓ |
|:--|--:|--:|--:|--:|
| MPC | 179.56 ± 0.16 | 86.20 ± 0.33% | 200.0 ± 0.0 | 5.156 ± 0.029 |
| BC | 49.91 ± 23.93 | 6.60 ± 2.62% | 113.3 ± 47.5 | 0.520 ± 0.013 |
| **DAgger** | 133.29 ± 15.58 | 38.65 ± 10.55% | 193.4 ± 13.8 | 0.512 ± 0.004 |
| BC → PPO (clip) | 55.86 ± 18.78 | 4.15 ± 4.05% | 153.3 ± 42.8 | 0.509 ± 0.003 |
| BC → PPO (KL) | 42.58 ± 12.84 | 4.25 ± 1.23% | 109.3 ± 25.7 | 0.511 ± 0.006 |
| DAgger → PPO (clip) | 59.15 ± 30.18 | 7.40 ± 6.92% | 156.1 ± 52.8 | 0.510 ± 0.003 |

[Control metrics](results/final_metrics.csv) · [PPO metrics](results/ppo_metrics.csv) · [Trajectory comparison](results/final_comparison.png) · [PPO vs. MPC](results/ppo_vs_mpc.png)

**Staying on the track was easier than balancing.** DAgger averaged 193.4 of 200 steps, but only 77.3 steps upright. On [seed 20001](results/comparison_seed20001.png), BC left the track after 50 steps, DAgger lasted 156 and MPC completed all 200. Upright fraction counts steps with `cos(θ) > 0.95` (about 18.2° either side of vertical) and always divides by 200. An early exit earns no further upright time.

[The evaluator](../visualize.py) warms up each controller before timing. Pixel-policy latency includes frame stacking and device transfers but excludes rendering and simulation. The table uses the MPC timing from the main comparison. The separate PPO evaluation timed MPC again. These measurements used an Apple M5 Max (CPU for MPC, MPS for neural networks), Python 3.12.15 and PyTorch 2.16.0. The two backends make this a comparison of deployed configurations.

## How the models were selected

The runner ranked each grid by mean return on **five validation starts** (seeds 10000–10004). The outlined cells won. None of these starts was used for the final table.

![Mean validation return for all nine MPC and nine DAgger settings, with the selected settings outlined](results/sweeps.svg)

### Planning horizon and optimization budget

With 40 Adam updates, increasing the horizon from 20 to 25 steps raised return from **26.37 to 179.26**. Extending it to 30 steps added only 0.34 return at a cost of 0.31 ms/action. The 30-step planner won, but with only 20 updates its return fell to 41.05. A longer plan helped only when the optimizer could make use of it.

[MPC sweep](results/mpc_sweep.csv) · [Five initial positions and angles](results/mpc_initial_states.png)

### Learning from demonstrations and corrections

![All nine DAgger policies on seed 10000. Each row fixes the mixing rate, and columns use three, five or eight rounds.](media/aggregation.gif)

Each cell shows the **final policy of a separate training run** on the first validation start (seed 10000). Read across a row to vary the number of rounds, or down a column to vary the initial expert intervention probability. A label marks the time the cart left the track. No further actions are taken in that cell.

The bottom-right policy looks steady near the end of this example. Selection used all five validation returns, so a convincing finish in this one clip could not decide the winner.

[Collection](../collect.py) yielded 150 full episodes and **30,000 labeled frames**. Over 30 epochs, BC training MSE fell from 0.0919 to 0.0064. The final policy still averaged just 113.3 steps on unseen starts. Matching actions on expert trajectories did not guarantee recovery after a mistake.

[DAgger](../dagger.py) trained its own 30-epoch BC initialization, then added 10 episodes and trained for 10 more epochs per round. **β = 0.5, eight rounds** gave the highest validation return (143.83). At eight rounds, β = 0.8 spent slightly more time upright (44.8% vs. 42.3%) but had more variable returns (SD 50.08 vs. 10.65). The comparison with BC includes extra labels and training, so it does not isolate the effect of mixing alone.

![Validation return and upright fraction by DAgger round, starting with BC at round zero](results/dagger_curve_r8.png)

[BC loss](results/bc_loss.png) · [DAgger sweep](results/dagger_sweep.csv) · [Training-state coverage](results/dagger_b0.5_r8_coverage.png)

### Did reward-based fine-tuning help?

Each proximal policy optimization (PPO) run used 100,000 environment steps. The table reports the **final** policy from each run. Clipped PPO raised BC’s held-out return from 49.91 to 55.86 but reduced upright time. Starting from DAgger, it cut return from 133.29 to 59.15. None of the PPO variants beat the unmodified DAgger policy in this run.

The [DAgger-initialized training log](results/ppo_dagger.csv) shows when performance dropped. On the five validation starts, return fell from 143.83 to 11.45 in the first 10,240 steps and recovered only to 57.99 by the end.

Clipped PPO gave BC two extra seconds on the track on average (5.665 to 7.665 s), while upright time fell from 0.660 to 0.415 s. The reward gives partial credit for height outside the upright band. A longer episode can therefore earn a higher return even if the pole spends less time upright.

The DAgger run suggests a useful follow-up. Compare a frozen visual encoder with a trainable one at matched seeds and step budgets. The current logs show when the policy degraded but cannot identify whether shared features, action noise or the update size caused the drop.

[Learning curves](results/ppo_learning_curves.png) · [BC + clip](results/ppo_clip.csv) · [BC + adaptive KL](results/ppo_kl.csv) · [DAgger + clip](results/ppo_dagger.csv)

## Independent MPC check on Linux

I repeated the nine planner settings on the same five validation starts and evaluated the winning configuration on the ten test starts (Linux CPU, Python 3.12.16, PyTorch 2.16.0, one PyTorch thread per process). Both runs selected **H = 30, N = 40**.

| Mean return | Original run | Linux check |
|:--|--:|--:|
| Validation, H = 30, N = 20 | 41.05 | 55.38 |
| Validation, H = 30, N = 40 | 179.60 | 179.59 |
| Test, H = 30, N = 40 | 179.56 | 179.55 |

The selected planner spent 86.20% of test time upright in both runs. The gap at 20 updates shows why matching the winning score alone does not establish agreement across the sweep. The Linux check ran the horizons concurrently, so the timing columns are unsuitable for a hardware comparison. The learned-policy results above come from the original run.

[Linux planner results](results/mpc_linux.csv) · [Reproduction guide](reproducing.md) · [Analysis notebook](../analysis.ipynb)
