"""Run the full pipeline, same as colab.ipynb: MPC sweep -> collect demos with the best MPC ->
behavior cloning -> DAgger sweep over (beta, rounds) with the best MPC as the expert, plotting
each method with visualize.py, then all of them together, the DAgger per-round evaluation curve,
and a mean ± std table of return / upright fraction / length / ms per step.

    python run_all_methods.py

Edit the settings below to choose what to run. They match the settings cell in colab.ipynb.
"""

import os

import collect
import dagger
import il
import mpc
import visualize

# ---------------------------------------------------------------- settings
RUN_MPC = True       # sweep MPC over HORIZONS x N_ITERS and pick the best config
RUN_COLLECT = True   # collect demonstrations with the best MPC config
RUN_IL = True        # train behavior cloning on the collected demonstrations
RUN_DAGGER = True    # sweep DAgger over BETAS x ROUNDS and pick the best config

HORIZONS = [20, 25, 30]   # MPC planning horizons to sweep
N_ITERS = [5, 20, 40]     # gradient steps per control step to sweep
BEST_MPC = (30, 40)       # (horizon, n_iters) used if RUN_MPC is False

EPISODES = 150            # demonstrations to collect
WORKERS = 8               # parallel collection / DAgger labeling workers
RANDOM_INIT = False       # start demonstrations from random states

IL_EPOCHS = 30            # IL training epochs
DAGGER_EPOCHS = 10        # DAgger training epochs
BETAS = [0, 0.5, 0.8]     # DAgger expert-mix probability (decays as beta**round)
ROUNDS = [3, 5, 8]        # DAgger aggregation rounds
BEST_DAGGER = (0.5, 5)    # (beta, rounds) used if RUN_DAGGER is False

N_EVAL = 5                # evaluation episodes (same initial-state seeds for every method)
# -------------------------------------------------------------------------


if __name__ == "__main__":
    os.makedirs("ckpt", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

    # 1. MPC sweep
    horizon, n_iters = BEST_MPC
    if RUN_MPC:
        returns = {}
        for h in HORIZONS:
            for n in N_ITERS:
                returns[h, n] = mpc.main(h, n, save_gif=f"videos/mpc_H{h}_N{n}.gif")
        horizon, n_iters = max(returns, key=returns.get)
        print(f"\nbest MPC: horizon={horizon} n_iters={n_iters} return={returns[horizon, n_iters]:.1f}",
              flush=True)
    visualize.main(["mpc"], horizon, n_iters, out=f"videos/mpc_H{horizon}_N{n_iters}.png")

    # 2. Collect demonstrations with the best MPC
    data = f"data/mpc_demos_H{horizon}_N{n_iters}.npz"
    if RUN_COLLECT:
        collect.main(horizon, n_iters, episodes=EPISODES, workers=WORKERS, out=data, random_init=RANDOM_INIT)

    # 3. Imitation learning (behavior cloning)
    bc_ckpt = f"ckpt/il_H{horizon}_N{n_iters}.pt"
    if RUN_IL:
        il.main(data, IL_EPOCHS, save=bc_ckpt, save_gif=f"videos/il_H{horizon}_N{n_iters}.gif")
        visualize.main(["bc"], horizon, n_iters, bc_ckpt=bc_ckpt, out=f"videos/il_H{horizon}_N{n_iters}.png")

    # 4. DAgger sweep, labeled by the best MPC
    beta, rounds = BEST_DAGGER
    if RUN_DAGGER:
        returns = {}
        for b in BETAS:
            for r in ROUNDS:
                name = f"dagger_H{horizon}_N{n_iters}_b{b}_r{r}"
                policy = dagger.main(
                    data, horizon=horizon, n_iters=n_iters, rounds=r, beta=b, workers=WORKERS,
                    epochs=DAGGER_EPOCHS, n_eval=N_EVAL, save=f"ckpt/{name}.pt",
                    save_gif=f"videos/{name}.gif", save_coverage=f"videos/{name}_coverage.png",
                    save_history=f"ckpt/{name}_history.json",
                )
                ret, _, _ = il.evaluate(policy, N_EVAL)
                returns[b, r] = ret
                print(f"beta={b} rounds={r} eval_return={ret:.1f}", flush=True)
        beta, rounds = max(returns, key=returns.get)
        print(f"\nbest DAgger: beta={beta} rounds={rounds} return={returns[beta, rounds]:.1f}", flush=True)

    name = f"dagger_H{horizon}_N{n_iters}_b{beta}_r{rounds}"
    dagger_ckpt = f"ckpt/{name}.pt"
    if os.path.exists(dagger_ckpt):
        visualize.main(["dagger"], horizon, n_iters, dagger_ckpt=dagger_ckpt, out=f"videos/{name}.png")

    # Evaluation per DAgger round, one line per beta from its longest run
    histories = {f"beta={b}": f"ckpt/dagger_H{horizon}_N{n_iters}_b{b}_r{max(ROUNDS)}_history.json" for b in BETAS}
    histories = {label: path for label, path in histories.items() if os.path.exists(path)}
    if histories:
        visualize.plot_dagger_curve(histories, out=f"videos/dagger_curve_H{horizon}_N{n_iters}.png")

    # 5. Compare all methods
    models = ["mpc"]
    if os.path.exists(bc_ckpt):
        models.append("bc")
    if os.path.exists(dagger_ckpt):
        models.append("dagger")
    visualize.main(models, horizon, n_iters, bc_ckpt=bc_ckpt, dagger_ckpt=dagger_ckpt,
                   out=f"videos/all_H{horizon}_N{n_iters}.png")
    visualize.evaluate_methods(models, horizon, n_iters, bc_ckpt=bc_ckpt, dagger_ckpt=dagger_ckpt,
                               n_episodes=N_EVAL, out=f"videos/metrics_H{horizon}_N{n_iters}.csv")
