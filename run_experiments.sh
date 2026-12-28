#!/bin/bash
# Run from any directory: bash run_experiments.sh [--resume]
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --resume ) ]]; then
    echo "Usage: bash run_experiments.sh [--resume]" >&2
    exit 2
fi

PYTHON="$PWD/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Cannot find the project interpreter: $PYTHON" >&2
    exit 1
fi
sdk=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
if [[ -d "$sdk" ]]; then
    export SDKROOT="$sdk"
fi
export MPLBACKEND=Agg
mkdir -p data ckpt videos logs

echo "[0/10] Environment"
"$PYTHON" -c 'import sys, torch, il, visualize; print("Python:", sys.version.split()[0], "PyTorch:", torch.__version__, "MPS:", torch.backends.mps.is_available(), "Device:", il.DEVICE)'

# Only mark a command complete when both Python and tee succeed.
progress=logs/completed.txt
if [[ "${1:-}" != --resume ]]; then
    : > "$progress"
fi
run_logged() {
    local name="$1"
    shift
    if [[ -f "$progress" ]] && grep -Fxq "$name" "$progress"; then
        echo "Already completed: $name"
        return
    fi
    echo "[$(date '+%F %T')] $name"
    if ! "$PYTHON" -u "$@" 2>&1 | tee "logs/$name.log"; then
        echo "Failed: $name. See logs/$name.log. Resume with: bash run_experiments.sh --resume" >&2
        exit 1
    fi
    echo "$name" >> "$progress"
}

# Rank the nine configurations by mean return on seeds 10000–10004.
rank_sweep() {
    "$PYTHON" - "$1" <<'PY'
import csv
import sys
from itertools import product

method = sys.argv[1]
if method == "mpc":
    fields, variables = ("H", "N"), ("H", "N")
    grid = product([20, 25, 30], [5, 20, 40])
    pattern = "videos/metrics_H{}_N{}.csv"
else:
    fields, variables = ("beta", "rounds"), ("B", "K")
    grid = product([0, 0.5, 0.8], [3, 5, 8])
    pattern = "videos/dagger_b{}_r{}_metrics.csv"

rows = []
for pair in grid:
    with open(pattern.format(*pair), newline="") as f:
        metrics = next(row for row in csv.DictReader(f)
                       if row["method"].lower().startswith(method))
    rows.append({**dict(zip(fields, pair)), **metrics})

rows.sort(key=lambda row: float(row["return_mean"]), reverse=True)
with open(f"videos/{method}_sweep.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
with open(f"logs/best_{method}.env", "w") as f:
    for var, field in zip(variables, fields):
        print(f"{var}={rows[0][field]}", file=f)
print("Best:", rows[0]["method"], "return:", rows[0]["return_mean"])
PY
}

echo "[1/10] MPC sweep"
for h in 20 25 30; do
    for n in 5 20 40; do
        run_logged "mpc_H${h}_N$n" visualize.py --models mpc \
            --horizon "$h" --n-iters "$n" --eval-episodes 5 --seed 10000 --wrap \
            --out "videos/mpc_H${h}_N$n.png" --metrics-out "videos/metrics_H${h}_N$n.csv"
    done
done
rank_sweep mpc
source logs/best_mpc.env
mpc_args=(--horizon "$H" --n-iters "$N")

echo "[2/10] Default, random and custom initial states"
run_logged mpc_default mpc.py "${mpc_args[@]}" --seed 0 --save-gif videos/mpc_default.gif
for seed in 0 1 2 3 4; do
    run_logged "mpc_random_$seed" mpc.py "${mpc_args[@]}" --seed "$seed" \
        --random_init --save-gif "videos/mpc_random_$seed.gif"
done
run_logged mpc_initial_states - "$H" "$N" <<'PY'
import sys
import matplotlib.pyplot as plt
import numpy as np
from env import CartPoleSwingUp, DT
from mpc import FOMPC, MPCConfig, run_episode

cfg = MPCConfig(horizon=int(sys.argv[1]), n_iters=int(sys.argv[2]))
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
for x, theta in [(0., np.pi), (-0.8, np.pi), (0.8, np.pi), (0., np.pi-0.3), (0., np.pi+0.3)]:
    states, actions, total = run_episode(CartPoleSwingUp(), FOMPC(cfg), seed=0,
                                         initial_state=[x, theta, 0., 0.])
    s = states.numpy()
    t = np.arange(len(s)) * DT
    label = f"x0={s[0,0]:.2f}, theta0={s[0,1]:.2f}, R={total:.1f}"
    print(label)
    axes[0].plot(t, s[:, 0], label=label)
    axes[1].plot(t, (s[:, 1] + np.pi) % (2*np.pi) - np.pi)
    axes[2].plot(t, actions.numpy().ravel())
for ax, name in zip(axes, ["Cart position (m)", "Pole angle (rad)", "Action"]):
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[-1].set_xlabel("Time (s)")
fig.tight_layout()
fig.savefig("videos/mpc_initial_states.png", dpi=200)
PY

echo "[3/10] Collect 150 MPC demonstrations"
run_logged collect collect.py "${mpc_args[@]}" --episodes 150 --workers 8 --out data/mpc_demos.npz
"$PYTHON" - <<'PY'
import numpy as np
with np.load("data/mpc_demos.npz") as data:
    for key in data.files:
        print(key, data[key].shape)
    print("Mean return:", data["returns"].mean())
PY

echo "[4/10] Behavior cloning"
run_logged bc il.py --data data/mpc_demos.npz --epochs 30 --lr 0.001 \
    --eval-every 5 --n-eval 5 --seed 0 --save ckpt/bc.pt --save-gif videos/bc.gif
run_logged bc_loss - <<'PY'
import re
import matplotlib.pyplot as plt

with open("logs/bc.log") as f:
    data = re.findall(r"epoch=\s*(\d+)\s+mse=([\d.]+)", f.read())
epochs, losses = zip(*[(int(e), float(loss)) for e, loss in data])
plt.figure(figsize=(8, 5))
plt.plot(epochs, losses, "o-", markersize=4)
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Behavior Cloning Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("videos/bc_loss.png", dpi=200)
PY

echo "[5/10] MPC vs. BC"
run_logged mpc_vs_bc visualize.py --models mpc bc "${mpc_args[@]}" --bc-ckpt ckpt/bc.pt \
    --eval-episodes 5 --seed 10000 --wrap --out videos/mpc_vs_bc.png --metrics-out videos/mpc_vs_bc.csv

echo "[6/10] DAgger sweep"
for b in 0 0.5 0.8; do
    for k in 3 5 8; do
        name="dagger_b${b}_r$k"
        run_logged "$name" dagger.py --data data/mpc_demos.npz "${mpc_args[@]}" \
            --beta "$b" --rounds "$k" --episodes-per-round 10 --bc-epochs 30 --epochs 10 \
            --workers 8 --lr 0.001 --n-eval 5 --seed 0 --save "ckpt/$name.pt" \
            --save-gif "videos/$name.gif" --save-coverage "videos/${name}_coverage.png" \
            --save-history "ckpt/${name}_history.json"
    done
done

echo "[7/10] DAgger learning curves and model selection"
for k in 3 5 8; do
    run_logged "dagger_curve_r$k" visualize.py --dagger-history \
        "ckpt/dagger_b0_r${k}_history.json" "ckpt/dagger_b0.5_r${k}_history.json" \
        "ckpt/dagger_b0.8_r${k}_history.json" --curve-out "videos/dagger_curve_r$k.png"
    for b in 0 0.5 0.8; do
        name="dagger_b${b}_r$k"
        run_logged "${name}_eval" visualize.py --models bc dagger --bc-ckpt ckpt/bc.pt \
            --dagger-ckpt "ckpt/$name.pt" --eval-episodes 5 --seed 10000 --wrap \
            --out "videos/${name}_comparison.png" --metrics-out "videos/${name}_metrics.csv"
    done
done
rank_sweep dagger
source logs/best_dagger.env
dagger_ckpt="ckpt/dagger_b${B}_r$K.pt"

echo "[8/10] Held-out MPC vs. BC vs. DAgger comparison"
comparison=(visualize.py --models mpc bc dagger "${mpc_args[@]}" --bc-ckpt ckpt/bc.pt
            --dagger-ckpt "$dagger_ckpt" --wrap)
run_logged final_comparison "${comparison[@]}" --seed 20000 --eval-episodes 10 \
    --out videos/final_comparison.png --metrics-out videos/final_metrics.csv
for seed in 20000 20001 20002 20003 20004; do
    run_logged "comparison_seed$seed" "${comparison[@]}" --seed "$seed" --out "videos/comparison_seed$seed.png"
done

echo "[9/10] PPO: BC + clip, BC + adaptive KL, DAgger + clip"
for name in ppo_clip ppo_kl ppo_dagger; do
    init=ckpt/bc.pt
    method=clip
    if [[ "$name" == ppo_kl ]]; then method=kl; fi
    if [[ "$name" == ppo_dagger ]]; then init="$dagger_ckpt"; fi
    run_logged "$name" ppo.py --bc-checkpoint "$init" --method "$method" \
        --total-steps 100000 --rollout-steps 1024 --epochs 4 --batch-size 64 --lr 0.00003 \
        --target-kl 0.01 --kl-beta 1.0 --n-eval 5 --save "ckpt/$name.pt" \
        --save-actor "ckpt/${name}_actor.pt" --log "videos/$name.csv"
done

run_logged ppo_comparison - "$H" "$N" <<'PY'
import csv
import sys
import matplotlib.pyplot as plt
import numpy as np
from env import CartPoleSwingUp, DT
from mpc import FOMPC, MPCConfig, run_episode
from visualize import evaluate_episodes, load_policy, rollout_il, wrap_theta

cfg = MPCConfig(horizon=int(sys.argv[1]), n_iters=int(sys.argv[2]))
models = {"MPC": cfg}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name in ["ppo_clip", "ppo_kl", "ppo_dagger"]:
    models[name] = load_policy(f"ckpt/{name}_actor.pt")
    with open(f"videos/{name}.csv", newline="") as f:
        history = list(csv.DictReader(f))
    steps = [int(row["steps"]) for row in history]
    for ax, key in zip(axes, ["eval_return", "upright"]):
        ax.plot(steps, [float(row[key]) for row in history], label=name)
for ax, title, target in zip(axes, ["Episode Return", "Upright Fraction"], [170, 0.8]):
    ax.axhline(target, color="red", linestyle="--", label="Bonus threshold")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(title)
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("videos/ppo_learning_curves.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
rows = []
for name, model in models.items():
    if name == "MPC":
        states, actions, _ = run_episode(CartPoleSwingUp(), FOMPC(cfg), seed=20000)
        s, a = states.numpy(), actions.numpy().ravel()
    else:
        s, a, _ = rollout_il(model, 20000)
    t = np.arange(len(a)) * DT
    for ax, series in zip(axes, [s[:, 0], wrap_theta(s[:, 1]), s[:, 2], s[:, 3], a]):
        ax.plot(t, series, label=name)
    row = {"method": name}
    for key, values in evaluate_episodes(model, n=10, seed=20000).items():
        row[key+"_mean"] = values.mean()
        row[key+"_std"] = values.std()
    rows.append(row)
    print(row)

for ax, label in zip(axes, ["x", "theta", "x_dot", "theta_dot", "action"]):
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend()
axes[-1].set_xlabel("Time (s)")
fig.tight_layout()
fig.savefig("videos/ppo_vs_mpc.png", dpi=200)
with open("videos/ppo_metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
PY

echo "[10/10] Results"
for report in mpc_sweep dagger_sweep final_metrics ppo_metrics; do
    echo "videos/$report.csv"
    column -s, -t < "videos/$report.csv"
done
echo "Finished. Results: $PWD/videos"
if [[ "$OSTYPE" == darwin* && -t 1 ]]; then
    open videos || echo "Open $PWD/videos to see the results."
fi
