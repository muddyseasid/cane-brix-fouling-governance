from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class EvapVersionError(Exception):
    """Base error for evaporator rule-version persistence."""


class OptimisticLockError(EvapVersionError):
    """Raised when a state transition sees a stale lock revision."""


class VersionNotFoundError(EvapVersionError):
    """Raised when a requested rule version does not exist."""


class BatchNotFoundError(EvapVersionError):
    """Raised when a retraction references an unknown batch key."""


@dataclass(frozen=True)
class RuleVersion:
    """Versioned parameterization propagated across evaporator alignment modules."""

    version_id: str
    brix_anchor: float = 65.0
    htc_anchor: float = 2400.0
    fouling_lr: float = 0.08
    decay_factor: float = 0.02
    clip_norm: float = 4.5
    brix_weight: float = 0.62
    htc_weight: float = 0.38
    invert_spike_limit: float = 3.2
    std_floor: float = 1e-6
    is_active: bool = True
    lock_rev: int = 1
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "brix_anchor": self.brix_anchor,
            "htc_anchor": self.htc_anchor,
            "fouling_lr": self.fouling_lr,
            "decay_factor": self.decay_factor,
            "clip_norm": self.clip_norm,
            "brix_weight": self.brix_weight,
            "htc_weight": self.htc_weight,
            "invert_spike_limit": self.invert_spike_limit,
            "std_floor": self.std_floor,
            "is_active": self.is_active,
            "lock_rev": self.lock_rev,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Idempotent ledger entry tracking one committed or retracted batch."""

    batch_key: str
    rule_version: str
    watermark_ts: float
    active_count: int
    masked_count: int
    status: str
    delta_payload: dict[str, Any] = field(default_factory=dict)
    digest: str = ""
    created_ts: float = 0.0
    is_duplicate: bool = False


@dataclass(frozen=True)
class FoulingSnapshot:
    """Point-in-time persistent snapshot of merged effect accumulators and weights."""

    snapshot_id: int
    rule_version: str
    lock_rev: int
    effect_states: dict[str, dict[str, Any]]
    theta_by_effect: dict[str, float]
    digest: str
    created_ts: float


@dataclass(frozen=True)
class RetractionResult:
    """Result returned after retracting a previously committed batch."""

    batch_key: str
    rule_version: str
    retracted_delta: dict[str, Any]
    already_retracted: bool
    new_lock_rev: int


@dataclass(frozen=True)
class RollbackResult:
    """Result returned after rolling back to an earlier rule version."""

    previous_version: str
    active_version: RuleVersion
    restored_snapshot: FoulingSnapshot | None
    isolated_stale_batches: int
