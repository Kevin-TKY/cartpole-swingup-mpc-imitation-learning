# Reproducing the experiments

[Overview](../README.md) · [Methods](methods.md) · [Recorded results](experiments.md)

Run commands from the repository root. Use Python 3.12 for the closest match to the original experiments. The simulator is implemented in PyTorch. A CPU is sufficient. The image policies select CUDA, Apple MPS or CPU in that order.

## Inspect the results without training

```bash
python3 analyze.py
python3 analyze.py --write-chart
```

The first command selects the winning settings from the archived sweeps and computes the time breakdown. The second regenerates [the chart](results/time_budget.svg). Both use the Python standard library. The [notebook](../analysis.ipynb) includes saved outputs and runs in a Python 3.10+ kernel.

## Set up and test

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python mpc.py --seed 0 --save-gif videos/mpc.gif
```

The first MPC call invokes `torch.compile` and may take longer than a full episode. Use a working C++ toolchain for the compiled CPU backend. For debugging, prefix a command with `TORCH_COMPILE_DISABLE=1` to run the planner eagerly. Eager planning is substantially slower. Use [visualize.py](../visualize.py) for warmed-up latency measurements.

## Check the training pipeline

```bash
python quick_run.py
```

[This check](../quick_run.py) collects two demonstrations, trains BC, runs one DAgger round and performs 64 steps of each PPO variant. It saves the models under `artifacts/smoke/`, reloads the five actors and checks that they and MPC produce finite metrics on seed 20000. This small budget tests the interfaces. Use the full runner for performance comparisons.

## Run the benchmark

```bash
bash run_experiments.sh
```

The [Bash runner](../run_experiments.sh) uses `.venv/bin/python` when available, then falls back to `python3`. Set `PYTHON` to override it. The default of eight workers can consume substantial memory during compilation. Use `WORKERS=1 bash run_experiments.sh` to collect demonstrations and label learner rollouts in one process. Mixed DAgger rollouts query MPC online.

| Stage | Settings | Seeds |
|:--|:--|:--|
| Select MPC | Horizons 20, 25, 30 × Adam iterations 5, 20, 40 | 10000–10004 |
| [Collect demonstrations](../collect.py) | 150 attempts, retain complete episodes | 0–149 |
| BC | 30 epochs, batch size 256, learning rate 0.001 | Training seed 0 |
| Select DAgger | β of 0, 0.5, 0.8 × 3, 5, 8 rounds, 10 episodes and 10 epochs per round | Collection starts at 1000, validation 10000–10004 |
| Fine-tune | BC with clip or adaptive KL, DAgger with clip, 100,000 steps each | Collection starts at 0, validation 10000–10004 |
| Final comparison | Same ten starts for all six controllers | 20000–20009 |

Each sweep ranks final policies by mean validation return. The original winners were H = 30, N = 40 and β = 0.5 with eight rounds. The full run writes training data to `data/`, checkpoints to `ckpt/`, logs to `logs/` and figures, metrics and recordings to `videos/`. The archived evidence under `docs/` stays separate.

To resume an interrupted run with unchanged settings and outputs, use `bash run_experiments.sh --resume`. It skips names recorded in `logs/completed.txt` without checking configuration changes. A regular invocation resets progress and can overwrite previous output files.

### Replay the selected controllers

```bash
source logs/best_mpc.env
source logs/best_dagger.env
python visualize.py --models mpc bc dagger --horizon "$H" --n-iters "$N" \
  --bc-ckpt ckpt/bc.pt --dagger-ckpt "ckpt/dagger_b${B}_r${K}.pt" \
  --seed 20000 --eval-episodes 10 --wrap \
  --out videos/replay.png --metrics-out videos/replay.csv
```

For a standalone check of the archived planner, run the following twice. Use `--seed 10000 --eval-episodes 5` for validation and the command as shown for the test starts. Vary the horizon and iteration count over the grid above on validation only.

```bash
OMP_NUM_THREADS=1 python visualize.py --models mpc --horizon 30 --n-iters 40 \
  --seed 20000 --eval-episodes 10 --wrap \
  --out videos/planner.png --metrics-out videos/planner.csv
```

## Rebuild the animations

```bash
python make_demos.py --out artifacts/previews
```

[The renderer](../make_demos.py) uses the [16 original GIFs](recordings). It expands merged frames using their recorded durations, drops the extra post-action MPC frame and displays all panels at 20 Hz. The BC and DAgger clips use validation seed 10000. The MPC clips show one near-bottom reset and five randomized resets. These different reset modes produce different initial states even for the same seed.

The side-by-side chart estimates pole height from the red silhouette. The numeric evaluation uses the simulator angle. An early exit freezes the last available frame with an exit time. The nine DAgger panels show separate policies with different training budgets.

Omit `--out` to refresh the checked-in animations. To render a fresh full run with the same filenames, use `python make_demos.py --source videos --out artifacts/new-previews`. The side-by-side comparison always uses β = 0.5 and eight rounds and requires two full-length clips. A new run may select a different policy or end early.
