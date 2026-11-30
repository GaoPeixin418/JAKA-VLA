"""Deployable event-aware adaptive replanning and latency-aware chunk execution.

Uses ONLY deployable observations and policy outputs (no simulator ground truth):
1. Upcoming gripper transition anticipation in the active action chunk.
2. Inter-chunk prediction disagreement at overlapping future timestamps.
3. Proprioceptive joint tracking residual (||q_cmd - q_meas||).
4. Optional latency-aware asynchronous chunk splicing (RTC-style timestamp alignment).
"""
from dataclasses import dataclass, field
import numpy as np

from jaka_vla.control import ActionLayout


@dataclass
class AdaptiveReplanConfig:
    k_cruise: int = 25
    k_critical: int = 8
    k_min: int = 4
    gripper_lookahead: int = 20
    gripper_delta_thresh: float = 0.12
    gripper_active_thresh: float = 0.88
    disagreement_thresh_rad: float = 0.06
    tracking_residual_thresh_rad: float = 0.04
    cooldown_steps: int = 1


@dataclass
class ReplanDecision:
    replan_now: bool
    active_k: int
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class AdaptiveReplanScheduler:
    """Selects dynamic replanning horizon K_t from deployable execution signals."""

    def __init__(self, layout: ActionLayout, config: AdaptiveReplanConfig | None = None):
        self.layout = layout
        self.cfg = config or AdaptiveReplanConfig()
        self.reset()

    def reset(self):
        self.steps_since_replan = 0
        self.current_k = self.cfg.k_cruise
        self.last_disagreement = 0.0
        self.critical_countdown = 0
        self.history = []

    def on_new_chunk(self, chunk: np.ndarray, disagreement_rad: float = 0.0):
        """Update target K immediately after receiving a new action chunk."""
        chunk = np.asarray(chunk, dtype=np.float64)
        self.steps_since_replan = 0
        self.last_disagreement = float(disagreement_rad)
        reasons = []

        if self.last_disagreement >= self.cfg.disagreement_thresh_rad:
            reasons.append('chunk_disagreement')

        g_idx = self.layout.gripper_indices
        look = min(len(chunk), self.cfg.gripper_lookahead)
        if look > 1:
            g_win = chunk[:look, g_idx]
            g_span = float(np.max(g_win) - np.min(g_win))
            g_min = float(np.min(g_win))
            if g_span >= self.cfg.gripper_delta_thresh or g_min <= self.cfg.gripper_active_thresh:
                reasons.append('gripper_transition_anticipated')

        if reasons:
            self.current_k = self.cfg.k_critical
            self.critical_countdown = max(self.critical_countdown, self.cfg.cooldown_steps)
        elif self.critical_countdown > 0:
            self.critical_countdown -= 1
            self.current_k = self.cfg.k_critical
            reasons.append('critical_cooldown')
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
        metrics = {'steps_since_replan': self.steps_since_replan, 'current_k': self.current_k,
                   'last_disagreement_rad': self.last_disagreement}

        # 1. Proprioceptive tracking residual spike (only after k_min steps to avoid chattering)
        residual = 0.0
        if q_commanded is not None:
            j_idx = self.layout.joint_indices
            residual = float(np.max(np.abs(np.asarray(q_commanded)[j_idx] - np.asarray(q_measured)[j_idx])))
            metrics['tracking_residual_rad'] = residual
            if self.steps_since_replan >= self.cfg.k_min and residual >= self.cfg.tracking_residual_thresh_rad:
                reasons.append('tracking_residual_spike')

        # 2. Mid-chunk gripper transition entering imminent execution window
        g_idx = self.layout.gripper_indices
        imminent = min(len(remaining_chunk), max(self.cfg.k_critical, 6))
        if imminent > 0 and self.steps_since_replan >= self.cfg.k_critical:
            g_win = remaining_chunk[:imminent, g_idx]
            g_now = np.asarray(q_measured, dtype=np.float64)[g_idx]
            g_change = float(np.max(np.abs(g_win - g_now[None, :])))
            metrics['imminent_gripper_change'] = g_change
            if g_change >= self.cfg.gripper_delta_thresh:
                reasons.append('imminent_gripper_event')

        # 3. Scheduled horizon reached
        if self.steps_since_replan >= self.current_k:
            reasons.append('horizon_reached')

        replan_now = bool(reasons)
        decision = ReplanDecision(replan_now, self.current_k, reasons, metrics)
        self.history.append({'step': step, 'replan': replan_now, 'active_k': self.current_k, 'reasons': reasons, **metrics})
        return decision

    def on_step_executed(self):
        self.steps_since_replan += 1


class LatencyAwareChunkContinuity:
    """Timestamp-aligned action chunk manager with simulated/real inference latency.

    When inference starts at t_obs and finishes at t_obs + latency_steps:
    - During [t_obs, t_obs + latency_steps), the robot keeps executing the previous chunk.
    - When the new chunk arrives at t_obs + latency_steps, its prefix [0:latency_steps]
      corresponds to already-elapsed timestamps and is discarded; new_chunk[latency_steps:]
      is smoothly blended with remaining old predictions for the SAME future timestamps.
    """

    def __init__(self, layout: ActionLayout, blend_steps: int = 4, latency_steps: int = 0):
        if latency_steps < 0:
            raise ValueError('latency_steps must be >= 0')
        self.layout = layout
        self.blend_steps = blend_steps
        self.latency_steps = int(latency_steps)
        self.remaining = None

    def reset(self):
        self.remaining = None

    def replace(self, new_chunk: np.ndarray, latency_steps: int | None = None):
        """Splice new_chunk (predicted for t_obs) at current time t_obs + lat.

        Returns: (raw_aligned, blended_aligned, blend_count, disagreement_rad)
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
            idx = self.layout.joint_indices
            if overlap > 0:
                disagreement = float(np.max(np.abs(aligned[:overlap, idx] - self.remaining[:overlap, idx])))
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
