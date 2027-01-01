import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

# Synthetic samples exercise the plotting code without a local Nsight installation.
with patch.dict(sys.modules, {"ncu_report": SimpleNamespace(StallReason_wait=1, StallReason_sleep=2)}):
    from plot_timeline import plot_warp_states, warp_state_timeline


class WarpTimelineTests(unittest.TestCase):
    def test_top_reason_uses_samples_not_sum_of_shares(self):
        samples = [{"timestamp": 0, "stall_reason": 1}] * 100 + [
            {"timestamp": 10, "stall_reason": 2},
            {"timestamp": 20, "stall_reason": 2},
        ]
        action = SimpleNamespace(timed_warp_samples=lambda: samples)
        for cols in (1, 3, 8):
            with self.subTest(cols=cols):
                plot = "\n".join(plot_warp_states(action, rows=2, cols=cols, top=1))
                self.assertIn("stall reason: wait", plot)
                self.assertNotIn("stall reason: sleep", plot)

        span, shares = warp_state_timeline(action, 3)
        self.assertEqual(span, 20)
        self.assertEqual(shares["wait"], [1.0, 0.0, 0.0])
        self.assertEqual(shares["sleep"], [0.0, 1.0, 1.0])

    def test_no_samples(self):
        action = SimpleNamespace(timed_warp_samples=lambda: [])
        self.assertEqual(plot_warp_states(action, rows=2, cols=4, top=1), [])
