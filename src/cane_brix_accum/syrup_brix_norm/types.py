from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BucketMoments:
    """Exact integer micro-scaled centered moments for one evaporator effect bucket."""

    effect_id: str
    rule_version: str
    count: int
    brix_anchor: float
    htc_anchor: float
    sum_brix_q: int
    sum_brix_sq_q: int
    sum_htc_q: int
    sum_htc_sq_q: int
    brix_mean: float
    brix_std: float
    htc_mean: float
    htc_std: float
    is_empty: bool = False
    zero_var_guarded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "rule_version": self.rule_version,
            "count": self.count,
            "brix_anchor": self.brix_anchor,
            "htc_anchor": self.htc_anchor,
            "sum_brix_q": self.sum_brix_q,
            "sum_brix_sq_q": self.sum_brix_sq_q,
            "sum_htc_q": self.sum_htc_q,
            "sum_htc_sq_q": self.sum_htc_sq_q,
            "brix_mean": self.brix_mean,
            "brix_std": self.brix_std,
            "htc_mean": self.htc_mean,
            "htc_std": self.htc_std,
            "is_empty": self.is_empty,
            "zero_var_guarded": self.zero_var_guarded,
        }


@dataclass(frozen=True)
class NormalizedSample:
    """Centered and guarded normalized telemetry sample for downstream fouling accumulation."""

    reading_id: str
    effect_id: str
    tube_shard_id: str
    event_ts: float
    rule_version: str
    is_active: bool
    brix_shifted_q: int
    htc_shifted_q: int
    brix_centered: float
    htc_centered: float
    brix_z: float
    htc_z: float
    steam_kpa: float
    invert_pct: float


@dataclass(frozen=True)
class EffectNormReport:
    """Per-effect summary emitted by SyrupBrixNormalizer."""

    effect_id: str
    active_count: int
    masked_count: int
    is_empty: bool
    zero_var_guarded: bool
    brix_mean: float
    brix_std: float
    htc_mean: float
    htc_std: float


@dataclass(frozen=True)
class SyrupNormBatchResult:
    """Complete normalized batch output paired with exact bucket moments."""

    batch_key: str
    rule_version: str
    samples: tuple[NormalizedSample, ...]
    moments_by_effect: dict[str, BucketMoments]
    reports_by_effect: dict[str, EffectNormReport]
