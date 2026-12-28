"""Exercise all six controllers on a tiny budget. Scores here are diagnostic only."""

import argparse
from pathlib import Path

import numpy as np
import torch

import collect
import dagger
import il
import ppo
import visualize
from mpc import MPCConfig


def main(out: Path):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    data = collect.main(episodes=2, workers=1, out=str(out / "demos.npz"))
    bc = str(out / "bc.pt")
    da = str(out / "dagger.pt")
    il.main(data, epochs=2, eval_every=1, n_eval=1, save=bc)
    dagger.main(
        data,
        rounds=1,
        episodes_per_round=1,
        bc_epochs=2,
        epochs=1,
        beta=0.5,
        workers=1,
        n_eval=1,
        save=da,
        save_history=str(out / "history.json"),
    )
    paths = {"bc": bc, "dagger": da}
    for name, init, method in (
        ("ppo_clip", bc, "clip"),
        ("ppo_kl", bc, "kl"),
        ("ppo_dagger", da, "clip"),
    ):
        paths[name] = str(out / f"{name}.pt")
        ppo.main(
            [
                "--bc-checkpoint",
                init,
                "--method",
                method,
                "--total-steps",
                "64",
                "--rollout-steps",
                "32",
                "--epochs",
                "1",
                "--batch-size",
                "16",
                "--n-eval",
                "1",
                "--save-actor",
                paths[name],
                "--log",
                str(out / f"{name}.csv"),
            ]
        )

    controllers = {"mpc": MPCConfig(), **{k: visualize.load_policy(v) for k, v in paths.items()}}
    for name, controller in controllers.items():
        stats = visualize.evaluate_episodes(controller, n=1, seed=20_000)
        if not all(np.isfinite(values).all() for values in stats.values()):
            raise ValueError(f"Non-finite metrics for {name}")
        print(f"{name} passed ({int(stats['length'][0])} steps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/smoke"))
    main(parser.parse_args().out)
