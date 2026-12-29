# Cart-Pole Swing-Up from Pixels

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

**Can a controller learn to swing a pole upright from just three grayscale frames?** A model predictive controller (MPC) knows the equations of motion and observes the full state. I used its actions to train a small convolutional network that controls the cart from images alone.

![Behavior cloning keeps swinging while DAgger holds the pole near the top for part of the episode](docs/media/imitation.gif)

Watch the red pole around **7 seconds**. Both policies can swing it up. On the left, behavior cloning (BC) swings through the top again. On the right, DAgger makes small corrections that keep the pole near the top for longer.

*Both recordings use the first validation start (seed 10000). The curves estimate tip height from the video pixels. The scores below come from simulator states on ten separate starts.*

## What changes when the learner makes a mistake?

BC learns from 30,000 examples of the expert driving. A single mistimed push changes the next few images. The learner may then need a recovery maneuver it rarely saw in training.

**Dataset aggregation (DAgger)** lets the learner drive during training and asks MPC what it would do at every state visited. The network trains again on the combined examples. The selected policy used eight rounds of corrections and needs only the camera frames at deployment.

[Watch all nine DAgger configurations](docs/experiments.md#learning-from-demonstrations-and-corrections) · [How the controllers work](docs/methods.md)

## How long does the pole stay upright?

![Mean time upright, elsewhere on the track and lost to early termination for all six controllers](docs/results/time_budget.svg)

DAgger kept the cart on the track for **9.67 of 10 seconds** on average. The pole was upright for **3.865 seconds**, up from **0.660** with BC. These times add up all visits to the upright band, including brief passes through it.

| Controller | Mean return | Time upright | ms/action |
|:--|--:|--:|--:|
| MPC | 179.56 | 86.20% | 5.156 |
| BC | 49.91 | 6.60% | 0.520 |
| DAgger | 133.29 | 38.65% | 0.512 |

DAgger earned **2.67× BC’s return** with additional labels and training. Fine-tuning DAgger with clipped PPO reduced its return to **59.15**. On validation starts, most of the drop had already occurred by the first evaluation after training began.

A separate ablation showed that sharing the visual encoder can degrade the learned control policy. PPO clips only the policy objective, so the critic can still change the visual features the actor relies on while learning to predict returns. I fine-tuned a retrained DAgger policy with five PPO seeds. Blocking gradients from the critic to the encoder raised the mean validation return at 10,240 environment steps from **107.57** to **133.18**.

In the original comparison, each learned policy was trained once with seed 0 and evaluated on the same ten starts (seeds 20000–20009). Action timings on an Apple M5 Max use CPU for MPC and MPS for the networks, excluding rendering and simulation.

[Full results and limitations](docs/experiments.md) · [Explore the numbers](analysis.ipynb)

## How does the expert build momentum?

![MPC controls the cart from the default start and five randomized initial states](docs/media/planner.gif)

Every 50 ms, MPC looks 1.5 seconds ahead, optimizes 30 pushes and applies just the first one. Watch how the cart reverses direction as the pole rises. The top-left panel uses the usual hanging start. The other five use a wider range of positions, angles and velocities.

## Run it

Inspect the recorded results with Python 3.10+ and the standard library.

```bash
python3 analyze.py
```

To generate a swing-up on CPU, run the following from the repository root. The first run compiles the planner.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python mpc.py --seed 0 --save-gif videos/mpc.gif
```

[Quick training run, full benchmark and video generation](docs/reproducing.md)

## Credits

This project grew out of Cornell CS 4789/5789. The course supplied the simulator, training scaffolding and plotting utilities. My work covers the differentiable [MPC planner](mpc.py), [behavior cloning](il.py), [DAgger](dagger.py), and the comparison with [PPO fine-tuning](ppo.py).
