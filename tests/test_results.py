import unittest
from pathlib import Path

from PIL import Image, ImageSequence

import analyze
from make_demos import read_clip

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Evidence(unittest.TestCase):
    def test_selection_matches_held_out_controllers(self):
        methods = {row["method"] for row in analyze.read("final_metrics")}
        for key in ("mpc", "dagger"):
            grid = analyze.read(key + "_sweep")
            self.assertEqual(len({r["method"] for r in grid}), 9)
            self.assertTrue(all(int(r["episodes"]) == 5 for r in grid))
            self.assertIn(analyze.winner(key)["method"], methods)
        self.assertTrue(all(int(r["episodes"]) == 10 for r in analyze.read("final_metrics")))

    def test_ppo_initialization_and_budget(self):
        for name in ("ppo_clip", "ppo_kl", "ppo_dagger"):
            log = analyze.read(name)
            self.assertEqual((int(log[0]["steps"]), int(log[-1]["steps"])), (0, 100000))
        self.assertAlmostEqual(
            float(analyze.read("ppo_dagger")[0]["eval_return"]),
            float(analyze.winner("dagger")["return_mean"]),
            places=4,
        )

    def test_chart_rebuilds_from_tables(self):
        rows = analyze.controllers()
        for row in rows.values():
            self.assertAlmostEqual(sum(analyze.seconds(row)), 10.0)
        self.assertEqual(
            analyze.chart(rows), (DOCS / "results/time_budget.svg").read_text(encoding="utf-8")
        )

    def test_recordings_and_playback(self):
        clips = list((DOCS / "recordings").glob("*.gif"))
        self.assertEqual(len(clips), 16)
        starts = {read_clip(p)[0].tobytes() for p in clips if not p.name.startswith("mpc")}
        self.assertEqual(len(starts), 1)
        for name in ("imitation", "planner", "aggregation"):
            with Image.open(DOCS / "media" / (name + ".gif")) as gif:
                self.assertEqual(
                    sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif)), 10000
                )
