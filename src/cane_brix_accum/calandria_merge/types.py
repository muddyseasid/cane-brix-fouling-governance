from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class CalandriaMergeError(ValueError):
    """Raised on invalid calandria shard merge, version mismatch, or underflow retraction."""


@dataclass(frozen=True)
class ScaledMomentTuple:
    """Exact integer micro-scaled monoid state for order- and split-invariant reduction."""

    effect_id: str
    rule_version: str
    brix_anchor: float
    htc_anchor: float
    count: int = 0
    sum_brix_q: int = 0
    sum_brix_sq_q: int = 0
    sum_htc_q: int = 0
    sum_htc_sq_q: int = 0
    sum_weighted_grad_q: int = 0
    sum_weight_q: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "rule_version": self.rule_version,
            "brix_anchor": self.brix_anchor,
            "htc_anchor": self.htc_anchor,
            "count": self.count,
            "sum_brix_q": self.sum_brix_q,
            "sum_brix_sq_q": self.sum_brix_sq_q,
            "sum_htc_q": self.sum_htc_q,
            "sum_htc_sq_q": self.sum_htc_sq_q,
            "sum_weighted_grad_q": self.sum_weighted_grad_q,
            "sum_weight_q": self.sum_weight_q,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ScaledMomentTuple:
        return cls(
            effect_id=str(raw["effect_id"]),
            rule_version=str(raw["rule_version"]),
            brix_anchor=float(raw["brix_anchor"]),
            htc_anchor=float(raw["htc_anchor"]),
            count=int(raw["count"]),
            sum_brix_q=int(raw["sum_brix_q"]),
            sum_brix_sq_q=int(raw["sum_brix_sq_q"]),
            sum_htc_q=int(raw["sum_htc_q"]),
            sum_htc_sq_q=int(raw["sum_htc_sq_q"]),
            sum_weighted_grad_q=int(raw["sum_weighted_grad_q"]),
            sum_weight_q=int(raw["sum_weight_q"]),
        )


@dataclass(frozen=True)
class TubeShardAccumulator:
    """Partial calandria shard state produced by a single tube bundle worker."""

    shard_id: str
    rule_version: str
    tuples_by_effect: dict[str, ScaledMomentTuple]


@dataclass(frozen=True)
class MergedEffectState:
    """Floating-point projection of an exact integer ScaledMomentTuple."""

    effect_id: str
    rule_version: str
    count: int
    brix_mean: float
    brix_std: float
    htc_mean: float
    htc_std: float
    weighted_fouling_grad: float
    total_weight: float
    zero_var_guarded: bool
    exact_tuple: ScaledMomentTuple

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "rule_version": self.rule_version,
            "count": self.count,
            "brix_mean": self.brix_mean,
            "brix_std": self.brix_std,
            "htc_mean": self.htc_mean,
            "htc_std": self.htc_std,
            "weighted_fouling_grad": self.weighted_fouling_grad,
            "total_weight": self.total_weight,
            "zero_var_guarded": self.zero_var_guarded,
        }
