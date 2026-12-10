from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..evap_version_db.types import RuleVersion
from ..pan_stream_loader.types import BatchWindow, PanReading
from .types import InvertAlert, InvertGateReport, TubeWeightEntry

_EXP_LOWER_CLAMP = -700.0


def stable_exp_weights(scores: Mapping[str, float]) -> dict[str, float]:
    """Compute overflow/underflow-safe normalized exponential weights summing to 1.0."""
    if not scores:
        return {}
    finite_items = [(k, v) for k, v in sorted(scores.items()) if math.isfinite(v)]
    if not finite_items:
        uniform = 1.0 / len(scores)
        return {k: uniform for k in sorted(scores)}

    peak = max(v for _, v in finite_items)
    shifted_exp: list[tuple[str, float]] = []
    for key, val in finite_items:
        delta = val - peak
        if delta < _EXP_LOWER_CLAMP:
            shifted_exp.append((key, 0.0))
        else:
            shifted_exp.append((key, math.exp(delta)))

    denom = math.fsum(w for _, w in shifted_exp)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(finite_items)
        result = {k: uniform for k, _ in finite_items}
    else:
        result = {k: (w / denom) for k, w in shifted_exp}

    for key in sorted(scores):
        if key not in result:
            result[key] = 0.0
    return result


def _bounded_sigmoid_reliability(margin: float) -> float:
    """Evaluate 1 / (1 + exp(-margin)) safely across extreme magnitudes."""
    if margin >= 0.0:
        if margin > 700.0:
            return 1.0
        z = math.exp(-margin)
        return 1.0 / (1.0 + z)
    if margin < -700.0:
        return 0.0
    z = math.exp(margin)
    return z / (1.0 + z)


class InvertBiasGate:
    """Detects invert-sugar spikes, isolates outlier calandria readings, and weights effects safely."""

    def __init__(self, rule: RuleVersion) -> None:
        self._rule = rule

    @property
    def rule(self) -> RuleVersion:
        return self._rule

    def update_rule(self, rule: RuleVersion) -> None:
        self._rule = rule

    def score_reading(self, reading: PanReading) -> tuple[float, float, bool]:
        """Compute deterministic per-reading invert stability score, weight, and isolation flag."""
        limit = max(0.05, self._rule.invert_spike_limit)
        if reading.invert_pct > limit:
            excess = reading.invert_pct - limit
            return -excess * 2.5, 0.0, True
        headroom = limit - reading.invert_pct
        steam_factor = max(0.25, min(2.0, reading.steam_kpa / 160.0))
        raw_score = headroom * 1.4 - 0.15 * abs(steam_factor - 1.0)
        reliability = 0.25 + 0.75 * _bounded_sigmoid_reliability(raw_score)
        return raw_score, reliability, False

    def evaluate_window(self, window: BatchWindow) -> InvertGateReport:
        """Gate active readings, emit outlier alerts, and compute safe effect-level weights."""
        entries: dict[str, TubeWeightEntry] = {}
        alerts: list[InvertAlert] = []
        effect_scores: dict[str, list[float]] = {}
        isolated_count = 0
        passed_count = 0

        for item in window.masked_readings:
            r = item.reading
            if not item.is_active:
                entries[r.reading_id] = TubeWeightEntry(
                    reading_id=r.reading_id,
                    effect_id=r.effect_id,
                    tube_shard_id=r.tube_shard_id,
                    raw_score=0.0,
                    reliability_weight=0.0,
                    isolated=True,
                )
                continue

            raw_score, reliability, isolated = self.score_reading(r)
            if isolated:
                isolated_count += 1
                severity = "CRITICAL" if r.invert_pct > self._rule.invert_spike_limit * 1.5 else "WARN"
                alerts.append(
                    InvertAlert(
                        reading_id=r.reading_id,
                        effect_id=r.effect_id,
                        tube_shard_id=r.tube_shard_id,
                        invert_pct=r.invert_pct,
                        threshold=self._rule.invert_spike_limit,
                        severity=severity,
                        rule_version=self._rule.version_id,
                    )
                )
            else:
                passed_count += 1
                effect_scores.setdefault(r.effect_id, []).append(raw_score)

            entries[r.reading_id] = TubeWeightEntry(
                reading_id=r.reading_id,
                effect_id=r.effect_id,
                tube_shard_id=r.tube_shard_id,
                raw_score=raw_score,
                reliability_weight=reliability,
                isolated=isolated,
            )

        mean_effect_score = {
            eff: (math.fsum(vals) / len(vals)) for eff, vals in sorted(effect_scores.items()) if vals
        }
        attention_weights = stable_exp_weights(mean_effect_score)

        return InvertGateReport(
            batch_key=window.batch_key,
            rule_version=self._rule.version_id,
            entries_by_reading=entries,
            effect_attention_weights=attention_weights,
            alerts=tuple(alerts),
            isolated_count=isolated_count,
            active_passed_count=passed_count,
        )

    def rank_effect_risks(self, raw_scores: Mapping[str, float]) -> list[tuple[str, float]]:
        """Return deterministic descending risk weights across extreme raw anomaly logits."""
        weights = stable_exp_weights(raw_scores)
        return sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))

    def quarantine_summary(self, alerts: Sequence[InvertAlert]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for alert in alerts:
            counts[alert.effect_id] = counts.get(alert.effect_id, 0) + 1
        return dict(sorted(counts.items()))

    def evaluate_effect_drift_bands(
        self,
        window: BatchWindow,
    ) -> dict[str, dict[str, float | int | str]]:
        """Summarize per-effect invert concentration bands and quarantine ratios."""
        grouped: dict[str, list[PanReading]] = {}
        for item in window.masked_readings:
            if item.is_active:
                grouped.setdefault(item.reading.effect_id, []).append(item.reading)
        bands: dict[str, dict[str, float | int | str]] = {}
        limit = max(0.05, self._rule.invert_spike_limit)
        for eff_id, items in sorted(grouped.items()):
            inverts = [r.invert_pct for r in items]
            isolated_cnt = sum(1 for v in inverts if v > limit)
            peak_inv = max(inverts)
            mean_inv = math.fsum(inverts) / len(inverts)
            ratio = isolated_cnt / len(inverts)
            status = "QUARANTINED" if ratio >= 0.5 else ("DEGRADED" if isolated_cnt > 0 else "STABLE")
            bands[eff_id] = {
                "count": len(inverts),
                "isolated_count": isolated_cnt,
                "mean_invert_pct": round(mean_inv, 6),
                "peak_invert_pct": round(peak_inv, 6),
                "quarantine_ratio": round(ratio, 6),
                "band_status": status,
            }
        return bands
