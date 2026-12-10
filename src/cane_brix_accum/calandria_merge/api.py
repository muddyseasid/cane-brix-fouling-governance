from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any, Iterable, Mapping, Sequence

from ..evap_version_db.types import RuleVersion
from ..invert_bias_gate.types import InvertGateReport
from ..syrup_brix_norm.types import NormalizedSample, SyrupNormBatchResult
from .types import CalandriaMergeError, MergedEffectState, ScaledMomentTuple, TubeShardAccumulator

MOMENT_SCALE = 10**9
WEIGHT_SCALE = 10**9
GRAD_SCALE = 10**12
_DEC_MOMENT = Decimal(MOMENT_SCALE)
_DEC_MOMENT_SQ = Decimal(MOMENT_SCALE * MOMENT_SCALE)
_DEC_WEIGHT = Decimal(WEIGHT_SCALE)
_DEC_GRAD = Decimal(GRAD_SCALE)


def _quantize_int(val: Decimal, scale: Decimal) -> int:
    return int((val * scale).to_integral_value(rounding=ROUND_HALF_EVEN))


def merge_scaled_tuples(left: ScaledMomentTuple, right: ScaledMomentTuple) -> ScaledMomentTuple:
    """Associative, commutative exact integer merge of two calandria moment tuples."""
    if left.effect_id != right.effect_id:
        raise CalandriaMergeError(f"Effect mismatch: {left.effect_id} != {right.effect_id}")
    if left.rule_version != right.rule_version:
        raise CalandriaMergeError(f"Rule version mismatch during merge: {left.rule_version} != {right.rule_version}")
    if left.brix_anchor != right.brix_anchor or left.htc_anchor != right.htc_anchor:
        raise CalandriaMergeError("Anchor mismatch between scaled calandria tuples")
    return ScaledMomentTuple(
        left.effect_id, left.rule_version, left.brix_anchor, left.htc_anchor,
        left.count + right.count,
        left.sum_brix_q + right.sum_brix_q, left.sum_brix_sq_q + right.sum_brix_sq_q,
        left.sum_htc_q + right.sum_htc_q, left.sum_htc_sq_q + right.sum_htc_sq_q,
        left.sum_weighted_grad_q + right.sum_weighted_grad_q, left.sum_weight_q + right.sum_weight_q,
    )


def subtract_scaled_tuples(base: ScaledMomentTuple, delta: ScaledMomentTuple) -> ScaledMomentTuple:
    """Exact inverse retraction subtracting a previously merged batch delta."""
    if base.effect_id != delta.effect_id or base.rule_version != delta.rule_version:
        raise CalandriaMergeError("Cannot retract delta with mismatched effect_id or rule_version")
    if base.count < delta.count:
        raise CalandriaMergeError(f"Retraction underflow on {base.effect_id}: base={base.count} < delta={delta.count}")
    return ScaledMomentTuple(
        base.effect_id, base.rule_version, base.brix_anchor, base.htc_anchor,
        base.count - delta.count,
        base.sum_brix_q - delta.sum_brix_q, base.sum_brix_sq_q - delta.sum_brix_sq_q,
        base.sum_htc_q - delta.sum_htc_q, base.sum_htc_sq_q - delta.sum_htc_sq_q,
        base.sum_weighted_grad_q - delta.sum_weighted_grad_q, base.sum_weight_q - delta.sum_weight_q,
    )


def _project_mean_std(count: int, sum_q: int, sum_sq_q: int, anchor: float, std_floor: float) -> tuple[float, float, bool]:
    if count <= 0:
        return anchor, 1.0, False
    mean_val = float(Decimal(anchor) + Decimal(sum_q) / (Decimal(count) * _DEC_MOMENT))
    var_num = count * sum_sq_q - sum_q * sum_q
    if var_num <= 0:
        return mean_val, std_floor, True
    std_val = math.sqrt(max(0.0, float(Decimal(var_num) / (Decimal(count * count) * _DEC_MOMENT_SQ))))
    if not math.isfinite(std_val) or std_val < std_floor:
        return mean_val, std_floor, True
    return mean_val, std_val, False


class CalandriaMerger:
    """Bounded O(E) exact rational/integer accumulator merging multi-tube calandria shards."""

    def __init__(self, rule: RuleVersion) -> None:
        self._rule = rule
        self._state_by_version: dict[str, dict[str, ScaledMomentTuple]] = {rule.version_id: {}}

    @property
    def rule(self) -> RuleVersion:
        return self._rule

    def switch_rule(self, rule: RuleVersion) -> None:
        self._rule = rule
        self._state_by_version.setdefault(rule.version_id, {})

    def reset_active_state(self) -> None:
        self._state_by_version[self._rule.version_id] = {}

    def restore_from_snapshot(self, rule: RuleVersion, serialized_states: Mapping[str, dict[str, Any]]) -> None:
        self._rule = rule
        restored: dict[str, ScaledMomentTuple] = {}
        for eff_id, payload in sorted(serialized_states.items()):
            tup = ScaledMomentTuple.from_dict(payload)
            if tup.rule_version != rule.version_id:
                raise CalandriaMergeError(f"Snapshot tuple version {tup.rule_version} != active {rule.version_id}")
            restored[eff_id] = tup
        self._state_by_version[rule.version_id] = restored

    def build_batch_delta(
        self,
        norm_result: SyrupNormBatchResult,
        gate_report: InvertGateReport,
        governance_weights: Mapping[str, float] | None = None,
    ) -> dict[str, ScaledMomentTuple]:
        if norm_result.rule_version != self._rule.version_id or gate_report.rule_version != self._rule.version_id:
            raise CalandriaMergeError(f"Version mismatch building delta under {self._rule.version_id}")
        deltas: dict[str, ScaledMomentTuple] = {}
        for sample in norm_result.samples:
            if not sample.is_active:
                continue
            weight = gate_report.weight_for(sample.reading_id)
            if weight <= 0.0:
                continue
            if governance_weights is not None:
                weight *= governance_weights.get(sample.reading_id, 1.0)
                if weight <= 0.0:
                    continue
            tup = self._sample_to_tuple(sample, weight)
            prev = deltas.get(sample.effect_id)
            deltas[sample.effect_id] = tup if prev is None else merge_scaled_tuples(prev, tup)
        return dict(sorted(deltas.items()))

    def _sample_to_tuple(self, sample: NormalizedSample, weight: float) -> ScaledMomentTuple:
        bx_q, htc_q = sample.brix_shifted_q, sample.htc_shifted_q
        raw_grad = (
            Decimal(str(self._rule.brix_weight)) * (Decimal(bx_q) / (_DEC_MOMENT * Decimal("10")))
            - Decimal(str(self._rule.htc_weight)) * (Decimal(htc_q) / (_DEC_MOMENT * Decimal("400")))
        )
        w_dec = Decimal(str(round(weight, 9)))
        return ScaledMomentTuple(
            sample.effect_id, self._rule.version_id, self._rule.brix_anchor, self._rule.htc_anchor,
            1, bx_q, bx_q * bx_q, htc_q, htc_q * htc_q,
            _quantize_int(w_dec * raw_grad, _DEC_GRAD), _quantize_int(w_dec, _DEC_WEIGHT),
        )

    def build_shard_accumulator(
        self,
        shard_id: str,
        norm_result: SyrupNormBatchResult,
        gate_report: InvertGateReport,
        governance_weights: Mapping[str, float] | None = None,
    ) -> TubeShardAccumulator:
        return TubeShardAccumulator(
            shard_id,
            self._rule.version_id,
            self.build_batch_delta(norm_result, gate_report, governance_weights),
        )

    def merge_shards(self, shards: Sequence[TubeShardAccumulator]) -> dict[str, ScaledMomentTuple]:
        combined: dict[str, ScaledMomentTuple] = {}
        for shard in sorted(shards, key=lambda s: s.shard_id):
            if shard.rule_version != self._rule.version_id:
                raise CalandriaMergeError(f"Shard {shard.shard_id} version {shard.rule_version} != {self._rule.version_id}")
            for eff_id, tup in sorted(shard.tuples_by_effect.items()):
                prev = combined.get(eff_id)
                combined[eff_id] = tup if prev is None else merge_scaled_tuples(prev, tup)
        return dict(sorted(combined.items()))

    def apply_delta(self, delta_by_effect: Mapping[str, ScaledMomentTuple]) -> dict[str, MergedEffectState]:
        bucket = self._state_by_version.setdefault(self._rule.version_id, {})
        for eff_id, delta in sorted(delta_by_effect.items()):
            prev = bucket.get(eff_id)
            bucket[eff_id] = delta if prev is None else merge_scaled_tuples(prev, delta)
        return self.snapshot_merged_states()

    def retract_delta(self, delta_by_effect: Mapping[str, ScaledMomentTuple]) -> dict[str, MergedEffectState]:
        bucket = self._state_by_version.setdefault(self._rule.version_id, {})
        for eff_id, delta in sorted(delta_by_effect.items()):
            prev = bucket.get(eff_id)
            if prev is None:
                raise CalandriaMergeError(f"Cannot retract missing effect {eff_id}")
            updated = subtract_scaled_tuples(prev, delta)
            if updated.count == 0:
                bucket.pop(eff_id, None)
            else:
                bucket[eff_id] = updated
        return self.snapshot_merged_states()

    def export_raw_tuples(self) -> dict[str, dict[str, Any]]:
        bucket = self._state_by_version.get(self._rule.version_id, {})
        return {eff_id: tup.to_dict() for eff_id, tup in sorted(bucket.items())}

    def snapshot_merged_states(self) -> dict[str, MergedEffectState]:
        bucket = self._state_by_version.get(self._rule.version_id, {})
        result: dict[str, MergedEffectState] = {}
        for eff_id, tup in sorted(bucket.items()):
            bx_m, bx_s, bx_g = _project_mean_std(tup.count, tup.sum_brix_q, tup.sum_brix_sq_q, tup.brix_anchor, self._rule.std_floor)
            htc_m, htc_s, htc_g = _project_mean_std(tup.count, tup.sum_htc_q, tup.sum_htc_sq_q, tup.htc_anchor, self._rule.std_floor)
            tot_w = float(Decimal(tup.sum_weight_q) / _DEC_WEIGHT)
            w_grad = float((Decimal(tup.sum_weighted_grad_q) * _DEC_WEIGHT) / (Decimal(tup.sum_weight_q) * _DEC_GRAD)) if tup.sum_weight_q > 0 else 0.0
            result[eff_id] = MergedEffectState(eff_id, tup.rule_version, tup.count, bx_m, bx_s, htc_m, htc_s, w_grad, tot_w, bx_g or htc_g, tup)
        return result

    def global_weighted_gradient(self, states: Iterable[MergedEffectState] | None = None) -> float:
        items = list(states) if states is not None else list(self.snapshot_merged_states().values())
        if not items:
            return 0.0
        num = math.fsum(s.weighted_fouling_grad * s.total_weight for s in items)
        den = math.fsum(s.total_weight for s in items)
        return (num / den) if den > 0.0 else 0.0
