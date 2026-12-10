from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class VersionIsolationError(RuntimeError):
    """Raised when fouling gradients from a mismatched rule version enter the scheduler."""


@dataclass(frozen=True)
class ClipReport:
    """Deterministic L2 norm clipping diagnostic for a fouling gradient step."""

    raw_l2_norm: float
    clip_norm: float
    scale_factor: float
    was_clipped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_l2_norm": self.raw_l2_norm,
            "clip_norm": self.clip_norm,
            "scale_factor": self.scale_factor,
            "was_clipped": self.was_clipped,
        }


@dataclass(frozen=True)
class FoulingGradState:
    """Version-isolated fouling resistance parameter vector and step metadata."""

    rule_version: str
    step_count: int
    theta_by_effect: dict[str, float]
    pending_micro_steps: int = 0
    last_clip: ClipReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "step_count": self.step_count,
            "theta_by_effect": dict(sorted(self.theta_by_effect.items())),
            "pending_micro_steps": self.pending_micro_steps,
            "last_clip": self.last_clip.to_dict() if self.last_clip else None,
        }


@dataclass(frozen=True)
class FoulingStepResult:
    """Output emitted after computing or flushing a fouling thermal-resistance update."""

    rule_version: str
    step_index: int
    raw_gradients: dict[str, float]
    clipped_gradients: dict[str, float]
    theta_by_effect: dict[str, float]
    clip_report: ClipReport
    effective_lr: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "raw_gradients": dict(sorted(self.raw_gradients.items())),
            "clipped_gradients": dict(sorted(self.clipped_gradients.items())),
            "theta_by_effect": dict(sorted(self.theta_by_effect.items())),
            "clip_report": self.clip_report.to_dict(),
            "effective_lr": self.effective_lr,
            "warnings": list(self.warnings),
        }
