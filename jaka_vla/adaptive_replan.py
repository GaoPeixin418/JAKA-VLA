"""Deployable Phase-Locked Event-Aware Adaptive Replanning (v2) & Latency-Aware Chunking.

Uses ONLY deployable observations and policy outputs (no simulator ground truth):
1. Transit Commitment (K_cruise): preserves trajectory coherence during free-space approach;
   disagreement is measured ONLY on the short near-term prefix (first 6 steps) with an
   anomaly threshold to prevent approach-phase mode switching.
2. Targeted Pre-Grasp Visual Alignment: when an upcoming gripper closure is anticipated
   inside the active chunk at relative index t_close, schedules a targeted alignment replan
   at max(k_min, t_close - pregrasp_lead_steps) so the wrist camera gets a fresh close-up
   observation right before final descent & closure (bounding staleness without K=8 chatter).
3. Grasp Commitment Lock (K_commit): once gripper closing has begun, locks back to K_commit
   so close-and-lift executes smoothly without mid-grasp interruption, unless an extreme
   proprioceptive tracking residual anomaly occurs.
4. Latency-Aware Async Chunk Continuity: explicit timestamp-aligned chunk splicing for
   simulated or real inference latency (RTC-style).
"""
from dataclasses import dataclass, field
import numpy as np

from jaka_vla.control import ActionLayout


@dataclass
class AdaptiveReplanConfig:
    k_cruise: int = 25
    k_critical: int = 10
    k_commit: int = 25
    k_min: int = 6
    pregrasp_lead_steps: int = 8
    latency_steps: int = 0
    gripper_close_thresh: float = 0.85
    gripper_open_thresh: float = 0.88
    max_pregrasp_refinements: int = 2
    disagreement_prefix_steps: int = 6
    disagreement_thresh_rad: float = 0.15
    tracking_residual_thresh_rad: float = 0.08


@dataclass
class ReplanDecision:
    replan_now: bool
    active_k: int
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class AdaptiveReplanScheduler:
    """Phase-locked adaptive replanning scheduler (v2) using deployable signals only."""

    def __init__(self, layout: ActionLayout, config: AdaptiveReplanConfig | None = None):
        self.layout = layout
        self.cfg = config or AdaptiveReplanConfig()
        self.reset()

    def reset(self):
        self.steps_since_replan = 0
        self.current_k = self.cfg.k_cruise
        self.last_disagreement = 0.0
        self.pregrasp_refinements_used = 0
        self.grasp_committed = False
        self.history = []

    def on_new_chunk(self, chunk: np.ndarray, disagreement_rad: float = 0.0, q_measured: np.ndarray | None = None):
        """Determine target execution horizon K_t immediately after receiving a new chunk."""
        chunk = np.asarray(chunk, dtype=np.float64)
        self.steps_since_replan = 0
        self.last_disagreement = float(disagreement_rad)
        reasons = []

        g_idx = self.layout.gripper_indices
        # Check current gripper openness (from measured state if available, else chunk[0])
        g_now = (
            float(np.min(np.asarray(q_measured, dtype=np.float64)[g_idx]))
            if q_measured is not None
            else float(np.min(chunk[0, g_idx]))
        )
        g_cmd_start = float(np.min(chunk[0, g_idx]))

        # Phase 3: If gripper is already actively closing/closed, lock commitment
        if g_now < self.cfg.gripper_open_thresh or g_cmd_start < self.cfg.gripper_close_thresh:
            self.grasp_committed = True
            self.current_k = self.cfg.k_commit
            reasons.append('grasp_commit_lock')
            return self.current_k, reasons

        # If gripper reopened fully, reset commitment & refinement counter
        if self.grasp_committed and g_now >= self.cfg.gripper_open_thresh:
            self.grasp_committed = False
            self.pregrasp_refinements_used = 0

        # Phase 2 (v3): Latency-anticipatory pre-grasp alignment trigger.
        # Request replanning (pregrasp_lead_steps + latency_steps) BEFORE t_close so that
        # after inference latency elapses, the fresh aligned chunk arrives right at (t_close - pregrasp_lead_steps).
        total_lead = self.cfg.pregrasp_lead_steps + self.cfg.latency_steps
        scan_len = min(len(chunk), self.cfg.k_cruise + total_lead)
        g_min_per_step = np.min(chunk[:scan_len, g_idx], axis=1)
        close_indices = np.where(g_min_per_step < self.cfg.gripper_close_thresh)[0]

        if len(close_indices) > 0 and self.pregrasp_refinements_used < self.cfg.max_pregrasp_refinements:
            t_close = int(close_indices[0])
            if t_close > total_lead and t_close <= self.cfg.k_cruise + total_lead:
                k_target = max(self.cfg.k_min, min(self.cfg.k_cruise, t_close - total_lead))
                if k_target < self.cfg.k_cruise:
                    self.current_k = k_target
                    self.pregrasp_refinements_used += 1
                    reasons.append(f'pregrasp_align_tclose_{t_close}_lat_{self.cfg.latency_steps}')
                    return self.current_k, reasons

        # Phase 1: Severe near-term disagreement anomaly only
        if self.last_disagreement >= self.cfg.disagreement_thresh_rad:
            self.current_k = self.cfg.k_critical
            reasons.append('near_term_disagreement_anomaly')
        else:
            self.current_k = self.cfg.k_cruise

        return self.current_k, reasons

    def should_replan(
        self,
        step: int,
        remaining_chunk: np.ndarray | None,
        q_measured: np.ndarray,
        q_commanded: np.ndarray | None = None,
    ) -> ReplanDecision:
        """Decide whether to trigger a policy call at the current control step."""
        if step == 0 or remaining_chunk is None or len(remaining_chunk) == 0:
            return ReplanDecision(True, self.current_k, ['initial_or_empty'], {'steps_since_replan': self.steps_since_replan})

        reasons = []
        metrics = {
            'steps_since_replan': self.steps_since_replan,
            'current_k': self.current_k,
            'last_disagreement_rad': self.last_disagreement,
            'grasp_committed': self.grasp_committed,
        }

        # Emergency proprioceptive tracking residual spike (only after k_min)
        if q_commanded is not None:
            j_idx = self.layout.joint_indices
            residual = float(np.max(np.abs(np.asarray(q_commanded)[j_idx] - np.asarray(q_measured)[j_idx])))
            metrics['tracking_residual_rad'] = residual
            if self.steps_since_replan >= self.cfg.k_min and residual >= self.cfg.tracking_residual_thresh_rad:
                reasons.append('tracking_residual_spike')

        # Scheduled phase-locked horizon reached
        if self.steps_since_replan >= self.current_k:
            reasons.append('horizon_reached')

        replan_now = bool(reasons)
        decision = ReplanDecision(replan_now, self.current_k, reasons, metrics)
        self.history.append({'step': step, 'replan': replan_now, 'active_k': self.current_k, 'reasons': reasons, **metrics})
        return decision

    def on_step_executed(self):
        self.steps_since_replan += 1


class LatencyAwareChunkContinuity:
    """Timestamp-aligned action chunk manager with simulated/real inference latency."""

    def __init__(self, layout: ActionLayout, blend_steps: int = 4, latency_steps: int = 0, disagreement_prefix_steps: int = 6):
        if latency_steps < 0:
            raise ValueError('latency_steps must be >= 0')
        self.layout = layout
        self.blend_steps = blend_steps
        self.latency_steps = int(latency_steps)
        self.disagreement_prefix_steps = int(disagreement_prefix_steps)
        self.remaining = None

    def reset(self):
        self.remaining = None

    def replace(self, new_chunk: np.ndarray, latency_steps: int | None = None):
        """Splice new_chunk (predicted for t_obs) at current time t_obs + lat.

        Returns: (raw_aligned, blended_aligned, blend_count, near_term_disagreement_rad)
        """
        lat = self.latency_steps if latency_steps is None else int(latency_steps)
        new_arr = np.asarray(new_chunk, dtype=np.float64).copy()
        if new_arr.ndim != 2 or new_arr.shape[1] != self.layout.size or not np.isfinite(new_arr).all():
            raise ValueError('Invalid action chunk')
        if lat >= len(new_arr):
            raise ValueError(f'Latency {lat} >= chunk length {len(new_arr)}')

        aligned = new_arr[lat:].copy()
        raw_aligned = aligned.copy()
        n = 0
        disagreement = 0.0
        if self.remaining is not None and len(self.remaining) > 0:
            overlap = min(len(self.remaining), len(aligned))
            prefix = min(overlap, self.disagreement_prefix_steps)
            idx = self.layout.joint_indices
            if prefix > 0:
                disagreement = float(np.max(np.abs(aligned[:prefix, idx] - self.remaining[:prefix, idx])))
            n = min(overlap, self.blend_steps)
            if n > 0:
                weights = np.linspace(0.5, 1.0, n)[:, None]
                aligned[:n, idx] = weights * aligned[:n, idx] + (1.0 - weights) * self.remaining[:n, idx]
        self.remaining = aligned
        return raw_aligned, aligned.copy(), n, disagreement

    def pop(self) -> np.ndarray:
        if self.remaining is None or len(self.remaining) == 0:
            raise RuntimeError('Action queue exhausted')
        value = self.remaining[0].copy()
        self.remaining = self.remaining[1:]
        return value
