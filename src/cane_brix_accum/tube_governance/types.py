from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SHARD_STATUS_STABLE = "STABLE"
SHARD_STATUS_WATCH = "WATCH"
SHARD_STATUS_SUPPRESSED = "SUPPRESSED"

#: Sentinel suppress_threshold meaning the profile never fully suppresses a shard.
NEVER_SUPPRESS = 1e18


class TubeGovernanceError(ValueError):
    """Raised on invalid tube-bundle governance transitions or snapshot restore mismatch."""


@dataclass(frozen=True)
class SuppressionProfile:
    """Calandria tube-bundle suppression policy candidate traded off by adjudication.

    A profile couples two consumers of the same anomaly signal: down-weighting that
    protects heat-transfer/fouling estimates, and the weighted evidence stream that
    drives the acid-hydrolysis early warning. Stronger estimate suppression throttles
    the evidence stream (warning delay grows); lighter suppression keeps the warning
    timely but lets anomalous readings bias the estimates.
    """

    name: str
    soft_gain: float = 2.0
    warn_threshold: float = 2.0
    suppress_threshold: float = NEVER_SUPPRESS
    weight_floor: float = 0.0
    decay: float = 0.85
    evidence_gain: float = 1.0
    suppressed_evidence_rate: float = 0.2
    engage_fraction: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "soft_gain": self.soft_gain,
            "warn_threshold": self.warn_threshold,
            "suppress_threshold": self.suppress_threshold,
            "weight_floor": self.weight_floor,
            "decay": self.decay,
            "evidence_gain": self.evidence_gain,
            "suppressed_evidence_rate": self.suppressed_evidence_rate,
            "engage_fraction": self.engage_fraction,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SuppressionProfile:
        return cls(
            name=str(raw["name"]),
            soft_gain=float(raw["soft_gain"]),
            warn_threshold=float(raw["warn_threshold"]),
            suppress_threshold=float(raw["suppress_threshold"]),
            weight_floor=float(raw["weight_floor"]),
            decay=float(raw["decay"]),
            evidence_gain=float(raw["evidence_gain"]),
            suppressed_evidence_rate=float(raw["suppressed_evidence_rate"]),
            engage_fraction=float(raw["engage_fraction"]),
        )


@dataclass(frozen=True)
class AcidHydrolysisWarning:
    """Escalated early warning that a tube bundle shows persistent acid-hydrolysis invert drift."""

    tube_shard_id: str
    effect_ids: tuple[str, ...]
    evidence: float
    anomalous_seen: int
    delay_readings: int
    profile_name: str
    rule_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tube_shard_id": self.tube_shard_id,
            "effect_ids": list(self.effect_ids),
            "evidence": round(self.evidence, 9),
            "anomalous_seen": self.anomalous_seen,
            "delay_readings": self.delay_readings,
            "profile_name": self.profile_name,
            "rule_version": self.rule_version,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AcidHydrolysisWarning:
        return cls(
            tube_shard_id=str(raw["tube_shard_id"]),
            effect_ids=tuple(str(e) for e in raw["effect_ids"]),
            evidence=float(raw["evidence"]),
            anomalous_seen=int(raw["anomalous_seen"]),
            delay_readings=int(raw["delay_readings"]),
            profile_name=str(raw["profile_name"]),
            rule_version=str(raw["rule_version"]),
        )


@dataclass
class TubeShardGovernanceState:
    """Mutable per-tube-shard governance accumulator (bounded O(1) per shard)."""

    tube_shard_id: str
    status: str = SHARD_STATUS_STABLE
    persistence: float = 0.0
    evidence: float = 0.0
    last_weight: float = 1.0
    active_seen: int = 0
    anomalous_seen: int = 0
    warned: bool = False
    first_anomaly_ordinal: int | None = None
    warn_ordinal: int | None = None
    effect_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tube_shard_id": self.tube_shard_id,
            "status": self.status,
            "persistence": self.persistence,
            "evidence": self.evidence,
            "last_weight": self.last_weight,
            "active_seen": self.active_seen,
            "anomalous_seen": self.anomalous_seen,
            "warned": self.warned,
            "first_anomaly_ordinal": self.first_anomaly_ordinal,
            "warn_ordinal": self.warn_ordinal,
            "effect_ids": list(self.effect_ids),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TubeShardGovernanceState:
        return cls(
            tube_shard_id=str(raw["tube_shard_id"]),
            status=str(raw["status"]),
            persistence=float(raw["persistence"]),
            evidence=float(raw["evidence"]),
            last_weight=float(raw["last_weight"]),
            active_seen=int(raw["active_seen"]),
            anomalous_seen=int(raw["anomalous_seen"]),
            warned=bool(raw["warned"]),
            first_anomaly_ordinal=(
                None if raw["first_anomaly_ordinal"] is None else int(raw["first_anomaly_ordinal"])
            ),
            warn_ordinal=None if raw["warn_ordinal"] is None else int(raw["warn_ordinal"]),
            effect_ids=tuple(str(e) for e in raw["effect_ids"]),
        )

    def snapshot(self) -> TubeShardGovernanceState:
        """Return a detached deep copy safe for immutable report views."""
        return TubeShardGovernanceState.from_dict(self.to_dict())


@dataclass(frozen=True)
class TubeGovernanceReport:
    """Per-batch governance output: causal per-reading weights, warnings, and shard views."""

    batch_key: str
    rule_version: str
    profile_name: str
    weights_by_reading: dict[str, float]
    shard_views: dict[str, TubeShardGovernanceState]
    warnings: tuple[AcidHydrolysisWarning, ...] = field(default_factory=tuple)
    suppressed_shards: tuple[str, ...] = field(default_factory=tuple)

    def weight_for(self, reading_id: str) -> float:
        return self.weights_by_reading.get(reading_id, 1.0)


@dataclass(frozen=True)
class PolicyEvaluation:
    """Measured two-criterion acceptance metrics for one suppression profile candidate."""

    profile_name: str
    max_htc_deviation: float
    max_theta_deviation: float
    max_warning_delay_readings: float
    unwarned_shards: int
    suppressed_shards: tuple[str, ...]
    warned_shards: tuple[str, ...]
    estimate_ok: bool
    warning_ok: bool

    def to_dict(self) -> dict[str, Any]:
        delay: float | None = self.max_warning_delay_readings
        if delay is not None and delay == float("inf"):
            delay = None
        return {
            "profile_name": self.profile_name,
            "max_htc_deviation": round(self.max_htc_deviation, 9),
            "max_theta_deviation": round(self.max_theta_deviation, 12),
            "max_warning_delay_readings": delay,
            "unwarned_shards": self.unwarned_shards,
            "suppressed_shards": list(self.suppressed_shards),
            "warned_shards": list(self.warned_shards),
            "estimate_ok": self.estimate_ok,
            "warning_ok": self.warning_ok,
        }


@dataclass(frozen=True)
class AdjudicationRecord:
    """Immutable adjudication evidence: every candidate's metrics, verdicts, and rationale."""

    rule_version: str
    chosen_profile: str | None
    all_criteria_met: bool
    estimate_tolerance_htc: float
    estimate_tolerance_theta: float
    warning_delay_budget: float
    ungoverned_max_htc_deviation: float
    ungoverned_max_theta_deviation: float
    evaluations: tuple[PolicyEvaluation, ...]
    rationale: tuple[str, ...]
    record_digest: str
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "chosen_profile": self.chosen_profile,
            "all_criteria_met": self.all_criteria_met,
            "estimate_tolerance_htc": self.estimate_tolerance_htc,
            "estimate_tolerance_theta": self.estimate_tolerance_theta,
            "warning_delay_budget": self.warning_delay_budget,
            "ungoverned_max_htc_deviation": round(self.ungoverned_max_htc_deviation, 9),
            "ungoverned_max_theta_deviation": round(self.ungoverned_max_theta_deviation, 12),
            "evaluations": [e.to_dict() for e in self.evaluations],
            "rationale": list(self.rationale),
            "record_digest": self.record_digest,
            "created_ts": self.created_ts,
        }
