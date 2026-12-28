"""Rebuild the time budget chart and compare archived scores without training dependencies."""

import argparse
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "docs/results"
NAMES = {
    "MPC": "MPC",
    "BC": "BC",
    "DAgger": "DAgger",
    "ppo_clip": "BC → PPO (clip)",
    "ppo_kl": "BC → PPO (KL)",
    "ppo_dagger": "DAgger → PPO (clip)",
}


def read(name, root=RESULTS):
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def winner(name):
    return max(read(name + "_sweep"), key=lambda row: float(row["return_mean"]))


def controllers():
    """Use MPC timing from the main comparison, excluding the repeated PPO baseline."""
    rows = read("final_metrics") + [r for r in read("ppo_metrics") if r["method"] != "MPC"]
    result = {}
    for row in rows:
        key = row["method"].split()[0]
        if key in result:
            raise ValueError(f"Duplicate controller {key}")
        result[key] = {k: float(v) for k, v in row.items() if k.endswith(("_mean", "_std"))}
    if result.keys() != NAMES.keys():
        raise ValueError("Incomplete controller comparison")
    return result


def seconds(row):
    upright = 10 * row["upright_mean"]
    active = row["length_mean"] / 20
    if not 0 <= upright <= active <= 10:
        raise ValueError("Inconsistent upright or episode duration")
    return upright, active - upright, 10 - active


def chart(rows):
    """Horizontal stacked bars on a fixed ten-second scale."""
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="420" viewBox="0 0 960 420" role="img" aria-labelledby="title desc">',
        '<title id="title">How much of each episode was upright?</title>',
        '<desc id="desc">Mean time upright, elsewhere on track, and lost to early exits over ten test starts.</desc>',
        '<rect width="960" height="420" fill="#f2f6fb" rx="14"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#162e48">',
    ]

    def label(x, y, text, size=16, weight=400, anchor="start"):
        elements.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{text}</text>'
        )

    def rect(x, y, w, h, color):
        elements.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    colors = ("#007768", "#8eb8ed", "#d8dfe8")
    label(24, 36, "How much of each episode was upright?", 24, 700)
    for x, color, text in zip(
        (24, 193, 475), colors, ("Upright", "On track, outside band", "Time lost to early exit")
    ):
        rect(x, 57, 17, 17, color)
        label(x + 26, 72, text)
    label(934, 72, "Mean upright", 16, 700, "end")
    for i, key in enumerate(NAMES):
        y = 99 + i * 47
        times = seconds(rows[key])
        label(24, y + 20, NAMES[key], 17, 600)
        x = 228
        for duration, color in zip(times, colors):
            rect(x, y, 58 * duration, 28, color)
            x += 58 * duration
        label(934, y + 20, f"{times[0]:.3f} s", 17, 700, "end")
    for t in range(0, 11, 2):
        label(228 + 58 * t, 398, f"{t} s", 15, 400, "middle")
    return "\n".join(elements + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-chart", action="store_true")
    args = parser.parse_args()
    for method in ("mpc", "dagger"):
        print("Selected", winner(method)["method"])
    results = controllers()
    print(f"{'Controller':22} {'Return':>8} {'Upright (s)':>13} {'On track (s)':>14}")
    for key, label in NAMES.items():
        row = results[key]
        upright, other, lost = seconds(row)
        print(f"{label:22} {row['return_mean']:8.2f} {upright:13.3f} {upright + other:14.3f}")
    if args.write_chart:
        (RESULTS / "time_budget.svg").write_text(chart(results), encoding="utf-8")
