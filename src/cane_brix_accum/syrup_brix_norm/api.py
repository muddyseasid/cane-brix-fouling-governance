from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from ..evap_version_db.types import RuleVersion
from ..pan_stream_loader.types import BatchWindow, MaskedReading
from .types import (
    BucketMoments,
    EffectNormReport,
    NormalizedSample,
    SyrupNormBatchResult,
)

MICRO_SCALE = 10**9
_DEC_SCALE = Decimal(MICRO_SCALE)
_DEC_SCALE_SQ = Decimal(MICRO_SCALE * MICRO_SCALE)


def quantize_shifted(value: float, anchor: float) -> int:
    """Convert (value - anchor) into an exact scaled integer without offset cancellation."""
    delta = Decimal(value) - Decimal(anchor)
    scaled = (delta * _DEC_SCALE).to_integral_value(rounding=ROUND_HALF_EVEN)
    return int(scaled)


def compute_exact_mean_std(
    count: int,
    sum_q: int,
    sum_sq_q: int,
    anchor: float,
    std_floor: float,
) -> tuple[float, float, bool]:
    """Compute high-precision mean and variance from arbitrary-precision shifted sums."""
    if count <= 0:
        return anchor, 1.0, False
    mean_shift = Decimal(sum_q) / (Decimal(count) * _DEC_SCALE)
    mean_val = float(Decimal(anchor) + mean_shift)
    var_num = count * sum_sq_q - sum_q * sum_q
    if var_num <= 0:
        return mean_val, std_floor, True
    var_dec = Decimal(var_num) / (Decimal(count * count) * _DEC_SCALE_SQ)
    std_val = math.sqrt(float(var_dec))
    if not math.isfinite(std_val) or std_val < std_floor:
        return mean_val, std_floor, True
    return mean_val, std_val, False


class SyrupBrixNormalizer:
    """High-offset shifted-center normalizer with zero-variance and empty-bucket guards."""

    def __init__(self, rule: RuleVersion) -> None:
        self._rule = rule

    @property
    def rule(self) -> RuleVersion:
        return self._rule

    def update_rule(self, rule: RuleVersion) -> None:
        self._rule = rule

    def _build_bucket_moments(
        self,
        effect_id: str,
        active_items: Sequence[MaskedReading],
    ) -> BucketMoments:
        if not active_items:
            return BucketMoments(
                effect_id=effect_id,
                rule_version=self._rule.version_id,
                count=0,
                brix_anchor=self._rule.brix_anchor,
                htc_anchor=self._rule.htc_anchor,
                sum_brix_q=0,
                sum_brix_sq_q=0,
                sum_htc_q=0,
                sum_htc_sq_q=0,
                brix_mean=self._rule.brix_anchor,
                brix_std=1.0,
                htc_mean=self._rule.htc_anchor,
                htc_std=1.0,
                is_empty=True,
                zero_var_guarded=False,
            )

        sum_brix_q = 0
        sum_brix_sq_q = 0
        sum_htc_q = 0
        sum_htc_sq_q = 0
        for item in active_items:
            r = item.reading
            bx_q = quantize_shifted(r.brix_deg, self._rule.brix_anchor)
            htc_q = quantize_shifted(r.htc_wm2k, self._rule.htc_anchor)
            sum_brix_q += bx_q
            sum_brix_sq_q += bx_q * bx_q
            sum_htc_q += htc_q
            sum_htc_sq_q += htc_q * htc_q

        n = len(active_items)
        brix_mean, brix_std, bx_guarded = compute_exact_mean_std(
            n, sum_brix_q, sum_brix_sq_q, self._rule.brix_anchor, self._rule.std_floor
        )
        htc_mean, htc_std, htc_guarded = compute_exact_mean_std(
            n, sum_htc_q, sum_htc_sq_q, self._rule.htc_anchor, self._rule.std_floor
        )
        return BucketMoments(
            effect_id=effect_id,
            rule_version=self._rule.version_id,
            count=n,
            brix_anchor=self._rule.brix_anchor,
            htc_anchor=self._rule.htc_anchor,
            sum_brix_q=sum_brix_q,
            sum_brix_sq_q=sum_brix_sq_q,
            sum_htc_q=sum_htc_q,
            sum_htc_sq_q=sum_htc_sq_q,
            brix_mean=brix_mean,
            brix_std=brix_std,
            htc_mean=htc_mean,
            htc_std=htc_std,
            is_empty=False,
            zero_var_guarded=bx_guarded or htc_guarded,
        )

    def normalize_window(
        self,
        window: BatchWindow,
        known_effects: Sequence[str] = (),
    ) -> SyrupNormBatchResult:
        """Normalize all active readings in a batch while isolating masked rows and empty effects."""
        grouped_all: dict[str, list[MaskedReading]] = {e: [] for e in known_effects}
        for item in window.masked_readings:
            if item.reading.is_padding:
                continue
            grouped_all.setdefault(item.reading.effect_id, []).append(item)

        moments_by_effect: dict[str, BucketMoments] = {}
        reports_by_effect: dict[str, EffectNormReport] = {}
        for effect_id in sorted(grouped_all):
            items = grouped_all[effect_id]
            active_items = [m for m in items if m.is_active]
            masked_cnt = len(items) - len(active_items)
            moments = self._build_bucket_moments(effect_id, active_items)
            moments_by_effect[effect_id] = moments
            reports_by_effect[effect_id] = EffectNormReport(
                effect_id=effect_id,
                active_count=len(active_items),
                masked_count=masked_cnt,
                is_empty=moments.is_empty,
                zero_var_guarded=moments.zero_var_guarded,
                brix_mean=moments.brix_mean,
                brix_std=moments.brix_std,
                htc_mean=moments.htc_mean,
                htc_std=moments.htc_std,
            )

        samples: list[NormalizedSample] = []
        for item in window.masked_readings:
            r = item.reading
            if not item.is_active:
                samples.append(
                    NormalizedSample(
                        reading_id=r.reading_id,
                        effect_id=r.effect_id,
                        tube_shard_id=r.tube_shard_id,
                        event_ts=r.event_ts,
                        rule_version=self._rule.version_id,
                        is_active=False,
                        brix_shifted_q=0,
                        htc_shifted_q=0,
                        brix_centered=0.0,
                        htc_centered=0.0,
                        brix_z=0.0,
                        htc_z=0.0,
                        steam_kpa=0.0,
                        invert_pct=0.0,
                    )
                )
                continue

            moments = moments_by_effect[r.effect_id]
            bx_q = quantize_shifted(r.brix_deg, self._rule.brix_anchor)
            htc_q = quantize_shifted(r.htc_wm2k, self._rule.htc_anchor)
            bx_centered = float(Decimal(bx_q) / _DEC_SCALE)
            htc_centered = float(Decimal(htc_q) / _DEC_SCALE)
            bx_diff = float(Decimal(r.brix_deg) - Decimal(moments.brix_mean))
            htc_diff = float(Decimal(r.htc_wm2k) - Decimal(moments.htc_mean))
            bx_z = 0.0 if (moments.zero_var_guarded and abs(bx_diff) < self._rule.std_floor) else (bx_diff / moments.brix_std)
            htc_z = 0.0 if (moments.zero_var_guarded and abs(htc_diff) < self._rule.std_floor) else (htc_diff / moments.htc_std)
            samples.append(
                NormalizedSample(
                    reading_id=r.reading_id,
                    effect_id=r.effect_id,
                    tube_shard_id=r.tube_shard_id,
                    event_ts=r.event_ts,
                    rule_version=self._rule.version_id,
                    is_active=True,
                    brix_shifted_q=bx_q,
                    htc_shifted_q=htc_q,
                    brix_centered=bx_centered,
                    htc_centered=htc_centered,
                    brix_z=bx_z,
                    htc_z=htc_z,
                    steam_kpa=r.steam_kpa,
                    invert_pct=r.invert_pct,
                )
            )

        return SyrupNormBatchResult(
            batch_key=window.batch_key,
            rule_version=self._rule.version_id,
            samples=tuple(samples),
            moments_by_effect=moments_by_effect,
            reports_by_effect=reports_by_effect,
        )
