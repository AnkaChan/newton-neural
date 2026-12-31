"""A small residual alone cannot certify a usable rollout."""

import unittest

from data_review.rollout_health import screen, summarize


def episode(*ratios, end="completed"):
    return {
        "end": end,
        "horizon": len(ratios),
        "steps_done": len(ratios),
        "steps": [{"ratio_max": r, "ratio_p99": 1.1, "r_rel": 0.001} for r in ratios],
    }


class TestHealth(unittest.TestCase):
    def test_isolated_spike(self):
        record = episode(1, 26.84, 1)
        record["steps"][1]["bad_edge_fraction"] = 0.0465
        self.assertEqual(screen(record), "overstretch")
        self.assertEqual(record["end"], "completed")
        self.assertEqual(screen(episode(5.0)), "completed")

    def test_missing_and_invalid(self):
        for record in (episode(), episode(float("nan")), episode(float("inf")), dict(episode(1), horizon=2)):
            self.assertNotEqual(screen(record), "completed")
        self.assertEqual(screen(episode(8, end="bad_edges")), "bad_edges")

    def test_archived_and_new(self):
        old = episode(151.98)
        new = dict(old, end="overstretch", legacy_end="completed")
        for record in (old, new):
            report = summarize([record, episode(1), episode(2, end="bad_edges")])
            self.assertEqual(report["completed"], 1)
            self.assertEqual(report["legacy_completed"], 2)
            self.assertEqual(report["worst_stretch"], 151.98)
