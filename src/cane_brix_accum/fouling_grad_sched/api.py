from __future__ import annotations

import math
from decimal import Decimal
from typing import Mapping

from ..calandria_merge.types import MergedEffectState, ScaledMomentTuple
from ..evap_version_db.types import RuleVersion
from .types import (
    ClipReport,
    FoulingGradState,
    FoulingStepResult,
    VersionIsolationError,
)

_WEIGHT_SCALE = Decimal(10**9)
_GRAD_SCALE = Decimal(10**12)


def clip_gradient_vector(
    gradients: Mapping[str, float],
    clip_norm: float,
) -> tuple[dict[str, float], ClipReport]:
    """Deterministically clip per-effect gradient vector by global L2 norm."""
    ordered = sorted(gradients.items())
    if not ordered:
        return {}, ClipReport(raw_l2_norm=0.0, clip_norm=clip_norm, scale_factor=1.0, was_clipped=False)

    sq_sum = math.fsum(val * val for _, val in ordered if math.isfinite(val))
    raw_norm = math.sqrt(max(0.0, sq_sum))
    if clip_norm > 0.0 and raw_norm > clip_norm:
        scale = clip_norm / raw_norm
        clipped = {eff: (val * scale if math.isfinite(val) else 0.0) for eff, val in ordered}
        return clipped, ClipReport(
            raw_l2_norm=raw_norm,
            clip_norm=clip_norm,
            scale_factor=scale,
            was_clipped=True,
        )
    cleaned = {eff: (val if math.isfinite(val) else 0.0) for eff, val in ordered}
    return cleaned, ClipReport(
        raw_l2_norm=raw_norm,
        clip_norm=clip_norm,
        scale_factor=1.0,
        was_clipped=False,
    )


class FoulingGradScheduler:
    """Micro-batch fouling resistance gradient accumulator with version isolation."""

    def __init__(self, rule: RuleVersion, initial_theta: float = 0.15) -> None:
        self._rule = rule
        self._initial_theta = initial_theta
        self._theta_by_version: dict[str, dict[str, float]] = {rule.version_id: {}}
        self._step_by_version: dict[str, int] = {rule.version_id: 0}
        self._pending_by_version: dict[str, dict[str, tuple[int, int]]] = {rule.version_id: {}}
        self._pending_steps: dict[str, int] = {rule.version_id: 0}
        self._last_clip: dict[str, ClipReport | None] = {rule.version_id: None}

    @property
    def rule(self) -> RuleVersion:
        return self._rule

    def switch_rule(self, rule: RuleVersion, clear_pending: bool = True) -> None:
        """Switch active rule version while isolating pending accumulators from old versions."""
        self._rule = rule
        vid = rule.version_id
        self._theta_by_version.setdefault(vid, {})
        self._step_by_version.setdefault(vid, 0)
        if clear_pending or vid not in self._pending_by_version:
            self._pending_by_version[vid] = {}
            self._pending_steps[vid] = 0
        self._last_clip.setdefault(vid, None)

    def restore_version_theta(
        self,
        rule: RuleVersion,
        theta_by_effect: Mapping[str, float],
        step_count: int = 0,
    ) -> None:
        """Restore persisted theta for a rolled-back rule version and clear stale buffers."""
        self._rule = rule
        vid = rule.version_id
        self._theta_by_version[vid] = {str(k): float(v) for k, v in sorted(theta_by_effect.items())}
        self._step_by_version[vid] = max(0, int(step_count))
        self._pending_by_version[vid] = {}
        self._pending_steps[vid] = 0
        self._last_clip[vid] = None

    def current_state(self) -> FoulingGradState:
        vid = self._rule.version_id
        return FoulingGradState(
            rule_version=vid,
            step_count=self._step_by_version.get(vid, 0),
            theta_by_effect=dict(sorted(self._theta_by_version.get(vid, {}).items())),
            pending_micro_steps=self._pending_steps.get(vid, 0),
            last_clip=self._last_clip.get(vid),
        )

    def _effective_learning_rate(self, step_index: int) -> float:
        decay = max(0.0, self._rule.decay_factor)
        return self._rule.fouling_lr / (1.0 + decay * step_index)

    def compute_aligned_theta(
        self,
        merged_states: Mapping[str, MergedEffectState],
    ) -> FoulingStepResult:
        """Deterministically derive fouling theta directly from cumulative exact effect states."""
        vid = self._rule.version_id
        raw_grads: dict[str, float] = {}
        for eff_id, state in sorted(merged_states.items()):
            if state.rule_version != vid:
                raise VersionIsolationError(
                    f"MergedEffectState for {eff_id} has version {state.rule_version} != active {vid}"
                )
            if state.count > 0:
                raw_grads[eff_id] = state.weighted_fouling_grad

        clipped, clip_report = clip_gradient_vector(raw_grads, self._rule.clip_norm)
        lr = self._rule.fouling_lr
        decay = max(0.0, min(0.5, self._rule.decay_factor))
        theta_out: dict[str, float] = {}
        for eff_id in sorted(clipped):
            updated = self._initial_theta * (1.0 - decay) + lr * clipped[eff_id]
            theta_out[eff_id] = max(0.0, updated)

        self._theta_by_version[vid] = dict(theta_out)
        self._step_by_version[vid] = self._step_by_version.get(vid, 0) + 1
        self._last_clip[vid] = clip_report
        warnings = ("gradient_clipped",) if clip_report.was_clipped else ()
        return FoulingStepResult(
            rule_version=vid,
            step_index=self._step_by_version[vid],
            raw_gradients=raw_grads,
            clipped_gradients=clipped,
            theta_by_effect=theta_out,
            clip_report=clip_report,
            effective_lr=lr,
            warnings=warnings,
        )

    def accumulate_micro_delta(
        self,
        delta_by_effect: Mapping[str, ScaledMomentTuple],
    ) -> int:
        """Buffer exact integer weighted gradients from a micro-batch without stepping theta yet."""
        vid = self._rule.version_id
        pending = self._pending_by_version.setdefault(vid, {})
        for eff_id, tup in sorted(delta_by_effect.items()):
            if tup.rule_version != vid:
                raise VersionIsolationError(
                    f"Micro-delta for {eff_id} belongs to {tup.rule_version}, active is {vid}"
                )
            prev_g, prev_w = pending.get(eff_id, (0, 0))
            pending[eff_id] = (prev_g + tup.sum_weighted_grad_q, prev_w + tup.sum_weight_q)
        self._pending_steps[vid] = self._pending_steps.get(vid, 0) + 1
        return self._pending_steps[vid]

    def flush_accumulated_step(self) -> FoulingStepResult:
        """Apply one batch-size-invariant parameter update from buffered integer micro-deltas."""
        vid = self._rule.version_id
        pending = self._pending_by_version.get(vid, {})
        raw_grads: dict[str, float] = {}
        for eff_id, (sum_g_q, sum_w_q) in sorted(pending.items()):
            if sum_w_q > 0:
                grad_dec = (Decimal(sum_g_q) * _WEIGHT_SCALE) / (Decimal(sum_w_q) * _GRAD_SCALE)
                raw_grads[eff_id] = float(grad_dec)

        step_idx = self._step_by_version.get(vid, 0)
        eff_lr = self._effective_learning_rate(step_idx)
        clipped, clip_report = clip_gradient_vector(raw_grads, self._rule.clip_norm)
        decay = max(0.0, min(0.5, self._rule.decay_factor))
        theta_map = self._theta_by_version.setdefault(vid, {})
        for eff_id, grad_val in sorted(clipped.items()):
            prev = theta_map.get(eff_id, self._initial_theta)
            theta_map[eff_id] = max(0.0, prev * (1.0 - decay) + eff_lr * grad_val)

        self._step_by_version[vid] = step_idx + 1
        self._pending_by_version[vid] = {}
        self._pending_steps[vid] = 0
        self._last_clip[vid] = clip_report
        warnings = ("gradient_clipped",) if clip_report.was_clipped else ()
        return FoulingStepResult(
            rule_version=vid,
            step_index=self._step_by_version[vid],
            raw_gradients=raw_grads,
            clipped_gradients=clipped,
            theta_by_effect=dict(sorted(theta_map.items())),
            clip_report=clip_report,
            effective_lr=eff_lr,
            warnings=warnings,
        )
