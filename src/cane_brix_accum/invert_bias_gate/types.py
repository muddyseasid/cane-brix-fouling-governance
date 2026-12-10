from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class InvertAlert:
    """Quarantine alert emitted when invert sugar concentration breaches rule limit."""

    reading_id: str
    effect_id: str
    tube_shard_id: str
    invert_pct: float
    threshold: float
    severity: str
    rule_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reading_id": self.reading_id,
            "effect_id": self.effect_id,
            "tube_shard_id": self.tube_shard_id,
            "invert_pct": self.invert_pct,
            "threshold": self.threshold,
            "severity": self.severity,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class TubeWeightEntry:
    """Per-reading reliability weight and isolation status from invert-bias monitoring."""

    reading_id: str
    effect_id: str
    tube_shard_id: str
    raw_score: float
    reliability_weight: float
    isolated: bool


@dataclass(frozen=True)
class InvertGateReport:
    """Batch-level summary of invert-bias gating, effect weights, and isolated readings."""

    batch_key: str
    rule_version: str
    entries_by_reading: dict[str, TubeWeightEntry]
    effect_attention_weights: dict[str, float]
    alerts: tuple[InvertAlert, ...] = field(default_factory=tuple)
    isolated_count: int = 0
    active_passed_count: int = 0

    def weight_for(self, reading_id: str) -> float:
        entry = self.entries_by_reading.get(reading_id)
        if entry is None or entry.isolated:
            return 0.0
        return entry.reliability_weight
