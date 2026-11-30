import unittest
import numpy as np

from jaka_vla.control import ActionLayout
from jaka_vla.adaptive_replan import (
    AdaptiveReplanConfig,
    AdaptiveReplanScheduler,
    LatencyAwareChunkContinuity,
)


class AdaptiveReplanTests(unittest.TestCase):
    def setUp(self):
        self.layout = ActionLayout((6, 6), (1, 1))

    def test_cruise_vs_gripper_critical_horizon(self):
        cfg = AdaptiveReplanConfig(k_cruise=25, k_critical=6, gripper_lookahead=15)
        sched = AdaptiveReplanScheduler(self.layout, cfg)

        # Open-gripper cruise chunk -> K_cruise
        cruise = np.zeros((50, 14), dtype=np.float64)
        cruise[:, [6, 13]] = 1.0
        k, reasons = sched.on_new_chunk(cruise, disagreement_rad=0.01)
        self.assertEqual(k, 25)
        self.assertEqual(reasons, [])

        # Upcoming gripper closure inside lookahead -> K_critical
        closing = cruise.copy()
        closing[10:, 6] = 0.1
        k, reasons = sched.on_new_chunk(closing, disagreement_rad=0.01)
        self.assertEqual(k, 6)
        self.assertIn('gripper_transition_anticipated', reasons)

    def test_disagreement_and_tracking_residual_trigger(self):
        cfg = AdaptiveReplanConfig(k_cruise=25, k_critical=8, k_min=4,
                                   disagreement_thresh_rad=0.05, tracking_residual_thresh_rad=0.03)
        sched = AdaptiveReplanScheduler(self.layout, cfg)
        chunk = np.zeros((50, 14))
        chunk[:, [6, 13]] = 1.0

        k, reasons = sched.on_new_chunk(chunk, disagreement_rad=0.08)
        self.assertEqual(k, 8)
        self.assertIn('chunk_disagreement', reasons)

        q_meas = np.zeros(14); q_meas[[6, 13]] = 1.0
        q_cmd = q_meas.copy(); q_cmd[0] = 0.05
        for _ in range(3):
            sched.on_step_executed()
        # Before k_min=4, residual does not trigger early replan
        dec = sched.should_replan(3, chunk[3:], q_meas, q_cmd)
        self.assertFalse(dec.replan_now)
        sched.on_step_executed()
        dec = sched.should_replan(4, chunk[4:], q_meas, q_cmd)
        self.assertTrue(dec.replan_now)
        self.assertIn('tracking_residual_spike', dec.reasons)

    def test_latency_aware_chunk_alignment_and_blending(self):
        cont = LatencyAwareChunkContinuity(self.layout, blend_steps=4, latency_steps=3)
        old = np.tile(np.arange(50, dtype=np.float64)[:, None], (1, 14))
        old[:, [6, 13]] = 1.0
        cont.replace(old, latency_steps=0)
        for _ in range(5):
            cont.pop()
        # Now remaining starts at timestamp 5
        self.assertAlmostEqual(cont.remaining[0, 0], 5.0)

        # New prediction made at t=2 with latency=3 arrives at t=5; aligned[0] should match t=5!
        new = np.tile((np.arange(50, dtype=np.float64) + 2.0)[:, None], (1, 14))
        new[:, 0] += 0.2  # slight disagreement on joint 0
        new[:, 6] = 0.0   # gripper should NOT be blended
        raw, blended, n, disagree = cont.replace(new, latency_steps=3)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(raw[0, 0], 5.2)
        self.assertAlmostEqual(blended[0, 0], 5.1)  # 0.5*5.2 + 0.5*5.0
        self.assertAlmostEqual(blended[0, 6], 0.0)  # gripper unblended
        self.assertAlmostEqual(disagree, 0.2)


if __name__ == '__main__':
    unittest.main()
