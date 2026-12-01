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

    def test_phase_locked_transit_pregrasp_and_commit(self):
        cfg = AdaptiveReplanConfig(k_cruise=25, k_critical=10, k_commit=25, k_min=6, pregrasp_lead_steps=8)
        sched = AdaptiveReplanScheduler(self.layout, cfg)
        q_open = np.zeros(14); q_open[[6, 13]] = 1.0

        # 1. Free-space transit stays at K_cruise=25 even with moderate tail noise
        cruise = np.zeros((50, 14), dtype=np.float64)
        cruise[:, [6, 13]] = 1.0
        k, reasons = sched.on_new_chunk(cruise, disagreement_rad=0.08, q_measured=q_open)
        self.assertEqual(k, 25)
        self.assertEqual(reasons, [])

        # 2. Upcoming gripper closure at t_close=22 triggers targeted pre-grasp replan at 22-8=14
        closing = cruise.copy()
        closing[22:, 6] = 0.1
        k, reasons = sched.on_new_chunk(closing, disagreement_rad=0.02, q_measured=q_open)
        self.assertEqual(k, 14)
        self.assertIn('pregrasp_align_tclose_22_lat_0', reasons)

        # 3. Once gripper starts closing (q_measured < 0.88), locks to K_commit=25
        q_closing = q_open.copy(); q_closing[6] = 0.6
        k, reasons = sched.on_new_chunk(closing, disagreement_rad=0.20, q_measured=q_closing)
        self.assertEqual(k, 25)
        self.assertIn('grasp_commit_lock', reasons)

    def test_severe_disagreement_and_tracking_residual_trigger(self):
        cfg = AdaptiveReplanConfig(k_cruise=25, k_critical=10, k_min=6,
                                   disagreement_thresh_rad=0.15, tracking_residual_thresh_rad=0.08)
        sched = AdaptiveReplanScheduler(self.layout, cfg)
        chunk = np.zeros((50, 14))
        chunk[:, [6, 13]] = 1.0
        q_meas = np.zeros(14); q_meas[[6, 13]] = 1.0

        # Severe near-term disagreement triggers k_critical=10
        k, reasons = sched.on_new_chunk(chunk, disagreement_rad=0.20, q_measured=q_meas)
        self.assertEqual(k, 10)
        self.assertIn('near_term_disagreement_anomaly', reasons)

        # Tracking residual spike triggers only after k_min=6
        q_cmd = q_meas.copy(); q_cmd[0] = 0.10
        for _ in range(5):
            sched.on_step_executed()
        dec = sched.should_replan(5, chunk[5:], q_meas, q_cmd)
        self.assertFalse(dec.replan_now)
        sched.on_step_executed()
        dec = sched.should_replan(6, chunk[6:], q_meas, q_cmd)
        self.assertTrue(dec.replan_now)
        self.assertIn('tracking_residual_spike', dec.reasons)

    def test_latency_aware_prefix_disagreement_and_alignment(self):
        cont = LatencyAwareChunkContinuity(self.layout, blend_steps=4, latency_steps=3, disagreement_prefix_steps=6)
        old = np.tile(np.arange(50, dtype=np.float64)[:, None], (1, 14))
        old[:, [6, 13]] = 1.0
        cont.replace(old, latency_steps=0)
        for _ in range(5):
            cont.pop()
        self.assertAlmostEqual(cont.remaining[0, 0], 5.0)

        new = np.tile((np.arange(50, dtype=np.float64) + 2.0)[:, None], (1, 14))
        new[:, 0] += 0.05   # small near-term disagreement
        new[20:, 0] += 0.90 # large far-tail divergence (should NOT inflate prefix disagreement!)
        new[:, 6] = 0.0
        raw, blended, n, disagree = cont.replace(new, latency_steps=3)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(raw[0, 0], 5.05)
        self.assertAlmostEqual(blended[0, 0], 5.025)
        self.assertAlmostEqual(blended[0, 6], 0.0)
        self.assertAlmostEqual(disagree, 0.05)


    def test_v3_latency_anticipatory_trigger(self):
        cfg = AdaptiveReplanConfig(k_cruise=25, k_critical=10, k_min=6, pregrasp_lead_steps=8, latency_steps=6)
        sched = AdaptiveReplanScheduler(self.layout, cfg)
        q_open = np.zeros(14); q_open[[6, 13]] = 1.0
        closing = np.zeros((50, 14), dtype=np.float64); closing[:, [6, 13]] = 1.0
        closing[24:, 6] = 0.1
        # total_lead = 8 + 6 = 14 -> request at 24 - 14 = 10 so arrival is at 10 + 6 = 16 (8 steps before close!)
        k, reasons = sched.on_new_chunk(closing, disagreement_rad=0.01, q_measured=q_open)
        self.assertEqual(k, 10)
        self.assertIn('pregrasp_align_tclose_24_lat_6', reasons)


if __name__ == '__main__':
    unittest.main()


    def test_bimanual_two_grasp_cycle_rearms_for_right_arm(self):
        """After left arm grasps and releases at relay, scheduler must re-arm for right arm pickup."""
        layout = ActionLayout((6, 6), (1, 1))
        cfg = AdaptiveReplanConfig(k_cruise=25, k_commit=25, k_min=6, pregrasp_lead_steps=8, latency_steps=6)
        sched = AdaptiveReplanScheduler(layout, cfg)

        # 1. Left arm anticipates closing at t_close=28 (total_lead=14 -> k=14)
        chunk1 = np.zeros((50, 14), dtype=np.float64)
        chunk1[:, 6] = 1.0
        chunk1[:, 13] = 1.0
        chunk1[28:, 6] = 0.2
        q_open = np.zeros(14); q_open[6] = 1.0; q_open[13] = 1.0
        k1, r1 = sched.on_new_chunk(chunk1, 0.0, q_open)
        self.assertEqual(k1, 14)
        self.assertTrue(any('pregrasp_align' in x for x in r1))

        # 2. Left arm actively grasping -> grasp commit lock
        q_left_closed = q_open.copy(); q_left_closed[6] = 0.35
        chunk2 = chunk1.copy(); chunk2[:, 6] = 0.2
        k2, r2 = sched.on_new_chunk(chunk2, 0.0, q_left_closed)
        self.assertEqual(k2, 25)
        self.assertIn('grasp_commit_lock', r2)
        self.assertTrue(sched.grasp_committed)

        # 3. Left arm released at relay (both grippers open), right arm anticipates closing at t_close=26
        chunk3 = np.zeros((50, 14), dtype=np.float64)
        chunk3[:, 6] = 1.0
        chunk3[:, 13] = 1.0
        chunk3[26:, 13] = 0.2
        k3, r3 = sched.on_new_chunk(chunk3, 0.0, q_open)
        self.assertFalse(sched.grasp_committed)
        self.assertEqual(k3, 12)
        self.assertTrue(any('pregrasp_align' in x for x in r3))
