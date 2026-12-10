from __future__ import annotations

import hashlib
import json
from typing import AbstractSet, Any, Mapping, Sequence

from ..evap_version_db.types import RuleVersion
from ..pan_stream_loader.types import BatchWindow
from .types import (
    NEVER_SUPPRESS,
    SHARD_STATUS_STABLE,
    SHARD_STATUS_SUPPRESSED,
    SHARD_STATUS_WATCH,
    AcidHydrolysisWarning,
    AdjudicationRecord,
    PolicyEvaluation,
    SuppressionProfile,
    TubeGovernanceError,
    TubeGovernanceReport,
    TubeShardGovernanceState,
)


def default_suppression_profiles() -> tuple[SuppressionProfile, SuppressionProfile, SuppressionProfile]:
    """Return the canonical light/balanced/strong adjudication candidate profiles."""
    return (
        SuppressionProfile(
            name="light",
            soft_gain=0.6,
            warn_threshold=2.0,
            suppress_threshold=NEVER_SUPPRESS,
            weight_floor=0.7,
            decay=0.9,
            evidence_gain=1.0,
            suppressed_evidence_rate=1.0,
        ),
        SuppressionProfile(
            name="balanced",
            soft_gain=2.0,
            warn_threshold=2.0,
            suppress_threshold=3.0,
            weight_floor=0.0,
            decay=0.85,
            evidence_gain=1.0,
            suppressed_evidence_rate=0.2,
        ),
        SuppressionProfile(
            name="strong",
            soft_gain=8.0,
            warn_threshold=2.0,
            suppress_threshold=0.5,
            weight_floor=0.0,
            decay=0.95,
            evidence_gain=1.0,
            suppressed_evidence_rate=0.05,
        ),
    )


def profile_by_name(name: str) -> SuppressionProfile:
    """Look up a canonical suppression profile by name."""
    for profile in default_suppression_profiles():
        if profile.name == name:
            return profile
    raise TubeGovernanceError(f"Unknown suppression profile: {name}")


def default_profile() -> SuppressionProfile:
    """Return the default (balanced) suppression profile."""
    return profile_by_name("balanced")


def _record_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


class TubeGovernance:
    """Persistent calandria tube-bundle anomaly governor with causal per-reading weights.

    Tracks chronic sub-limit invert-sugar drift per tube shard (acute spikes above
    ``invert_spike_limit`` remain handled by ``InvertBiasGate`` and are skipped here).
    Weights are a deterministic function of the canonical observation order, so replay
    of the same batch sequence reproduces bit-identical state. Masked (washout /
    padding / sentinel / future-fenced) rows never update governance state.
    """

    def __init__(self, rule: RuleVersion, profile: SuppressionProfile | None = None) -> None:
        self._rule = rule
        self._profile = profile if profile is not None else default_profile()
        self._state_by_version: dict[str, dict[str, TubeShardGovernanceState]] = {rule.version_id: {}}
        self._warnings_by_version: dict[str, list[AcidHydrolysisWarning]] = {rule.version_id: []}

    @property
    def rule(self) -> RuleVersion:
        return self._rule

    @property
    def profile(self) -> SuppressionProfile:
        return self._profile

    def set_profile(self, profile: SuppressionProfile) -> None:
        """Apply an adjudicated suppression profile to future observations."""
        self._profile = profile

    def switch_rule(self, rule: RuleVersion) -> None:
        """Switch active rule version, keeping per-version shard state isolated."""
        self._rule = rule
        self._state_by_version.setdefault(rule.version_id, {})
        self._warnings_by_version.setdefault(rule.version_id, [])

    def _bucket(self) -> dict[str, TubeShardGovernanceState]:
        return self._state_by_version.setdefault(self._rule.version_id, {})

    def _engage_level(self) -> float:
        limit = max(0.05, self._rule.invert_spike_limit)
        frac = min(1.0, max(0.05, self._profile.engage_fraction))
        return limit * frac

    def observe_window(
        self,
        window: BatchWindow,
        skip_reading_ids: AbstractSet[str] | None = None,
    ) -> TubeGovernanceReport:
        """Fold one causally fenced batch into per-shard governance state.

        ``skip_reading_ids`` excludes readings already isolated by the invert gate so
        chronic-drift tracking never double-counts acute spikes. The weight assigned to
        a reading depends only on its shard state before that reading, keeping the
        mapping deterministic for a fixed canonical observation order.
        """
        profile = self._profile
        engage = self._engage_level()
        skipped = skip_reading_ids if skip_reading_ids is not None else frozenset()
        bucket = self._bucket()
        warnings_out: list[AcidHydrolysisWarning] = []
        weights: dict[str, float] = {}

        for item in window.masked_readings:
            if not item.is_active:
                continue
            reading = item.reading
            if reading.reading_id in skipped:
                continue
            state = bucket.get(reading.tube_shard_id)
            if state is None:
                state = TubeShardGovernanceState(tube_shard_id=reading.tube_shard_id)
                bucket[reading.tube_shard_id] = state

            excess = max(0.0, reading.invert_pct - engage)
            if state.status == SHARD_STATUS_SUPPRESSED:
                weight = 0.0
                state.evidence += excess * profile.suppressed_evidence_rate
            else:
                weight = max(profile.weight_floor, 1.0 / (1.0 + profile.soft_gain * state.persistence))
                state.persistence = state.persistence * profile.decay + excess
                state.evidence += excess * weight * profile.evidence_gain

            state.active_seen += 1
            if excess > 0.0:
                state.anomalous_seen += 1
                if state.first_anomaly_ordinal is None:
                    state.first_anomaly_ordinal = state.anomalous_seen
            state.last_weight = weight
            if reading.effect_id not in state.effect_ids:
                state.effect_ids = tuple(sorted((*state.effect_ids, reading.effect_id)))
            weights[reading.reading_id] = weight

            if state.status == SHARD_STATUS_STABLE and state.anomalous_seen > 0:
                state.status = SHARD_STATUS_WATCH
            if not state.warned and state.anomalous_seen > 0 and state.evidence >= profile.warn_threshold:
                state.warned = True
                state.warn_ordinal = state.anomalous_seen
                warning = AcidHydrolysisWarning(
                    tube_shard_id=state.tube_shard_id,
                    effect_ids=state.effect_ids,
                    evidence=state.evidence,
                    anomalous_seen=state.anomalous_seen,
                    delay_readings=state.anomalous_seen - (state.first_anomaly_ordinal or state.anomalous_seen),
                    profile_name=profile.name,
                    rule_version=self._rule.version_id,
                )
                self._warnings_by_version.setdefault(self._rule.version_id, []).append(warning)
                warnings_out.append(warning)
            if state.status != SHARD_STATUS_SUPPRESSED and state.persistence >= profile.suppress_threshold:
                state.status = SHARD_STATUS_SUPPRESSED

        shard_views = {sid: st.snapshot() for sid, st in sorted(bucket.items())}
        suppressed = tuple(sid for sid, st in shard_views.items() if st.status == SHARD_STATUS_SUPPRESSED)
        return TubeGovernanceReport(
            batch_key=window.batch_key,
            rule_version=self._rule.version_id,
            profile_name=profile.name,
            weights_by_reading=weights,
            shard_views=shard_views,
            warnings=tuple(warnings_out),
            suppressed_shards=suppressed,
        )

    def shard_states(self) -> dict[str, TubeShardGovernanceState]:
        """Return detached copies of the active version's per-shard governance states."""
        return {sid: st.snapshot() for sid, st in sorted(self._bucket().items())}

    def warnings(self) -> tuple[AcidHydrolysisWarning, ...]:
        return tuple(self._warnings_by_version.get(self._rule.version_id, ()))

    def suppressed_shards(self) -> tuple[str, ...]:
        return tuple(
            sid for sid, st in sorted(self._bucket().items()) if st.status == SHARD_STATUS_SUPPRESSED
        )

    def status_summary(self) -> dict[str, Any]:
        states = self.shard_states()
        return {
            "rule_version": self._rule.version_id,
            "profile": self._profile.name,
            "engage_level": round(self._engage_level(), 9),
            "shards": {sid: st.to_dict() for sid, st in states.items()},
            "suppressed_shards": list(self.suppressed_shards()),
            "warned_shards": sorted(sid for sid, st in states.items() if st.warned),
            "warnings": [w.to_dict() for w in self.warnings()],
        }

    def export_state(self) -> dict[str, Any]:
        """Serialize active-version governance state for atomic snapshot persistence."""
        return {
            "rule_version": self._rule.version_id,
            "profile": self._profile.to_dict(),
            "shards": {sid: st.to_dict() for sid, st in sorted(self._bucket().items())},
            "warnings": [w.to_dict() for w in self.warnings()],
        }

    def restore_state(self, rule: RuleVersion, payload: Mapping[str, Any]) -> None:
        """Restore governance state persisted alongside a fouling snapshot (stream resume)."""
        vid = str(payload.get("rule_version", ""))
        if vid != rule.version_id:
            raise TubeGovernanceError(
                f"Governance snapshot version {vid} != active {rule.version_id}"
            )
        self._rule = rule
        raw_profile = payload.get("profile")
        if isinstance(raw_profile, Mapping):
            self._profile = SuppressionProfile.from_dict(dict(raw_profile))
        restored: dict[str, TubeShardGovernanceState] = {}
        for sid, raw in sorted(dict(payload.get("shards", {})).items()):
            restored[str(sid)] = TubeShardGovernanceState.from_dict(dict(raw))
        self._state_by_version[rule.version_id] = restored
        self._warnings_by_version[rule.version_id] = [
            AcidHydrolysisWarning.from_dict(dict(w)) for w in payload.get("warnings", [])
        ]


def adjudicate_suppression_profiles(
    evaluations: Sequence[PolicyEvaluation],
    *,
    rule_version: str,
    estimate_tolerance_htc: float,
    estimate_tolerance_theta: float,
    warning_delay_budget: float,
    ungoverned_max_htc_deviation: float,
    ungoverned_max_theta_deviation: float,
    created_ts: float = 0.0,
) -> AdjudicationRecord:
    """Adjudicate candidate suppression profiles against both acceptance criteria.

    Selects the candidate passing estimate stability (HTC/theta deviation within
    tolerance) and acid-hydrolysis warning timeliness (delay within budget, no
    unwarned anomalous shard) simultaneously, preferring the smallest HTC deviation
    with a deterministic name tie-break. The full evidence trail is preserved in the
    returned record.
    """
    ordered = tuple(sorted(evaluations, key=lambda e: e.profile_name))
    rationale: list[str] = []
    for ev in ordered:
        delay_txt = (
            "unwarned"
            if ev.unwarned_shards > 0
            else f"delay {ev.max_warning_delay_readings:.1f} <= {warning_delay_budget:.1f}"
            if ev.warning_ok
            else f"delay {ev.max_warning_delay_readings:.1f} > {warning_delay_budget:.1f}"
        )
        estimate_txt = (
            f"htc {ev.max_htc_deviation:.4f} <= {estimate_tolerance_htc:.4f} and "
            f"theta {ev.max_theta_deviation:.6f} <= {estimate_tolerance_theta:.6f}"
            if ev.estimate_ok
            else f"htc {ev.max_htc_deviation:.4f} or theta {ev.max_theta_deviation:.6f} "
            f"breaches tolerance ({estimate_tolerance_htc:.4f} / {estimate_tolerance_theta:.6f})"
        )
        verdict = "accepted" if (ev.estimate_ok and ev.warning_ok) else "rejected"
        rationale.append(
            f"profile '{ev.profile_name}': estimate stability "
            f"{'ok' if ev.estimate_ok else 'violated'} ({estimate_txt}); "
            f"acid-hydrolysis warning {'ok' if ev.warning_ok else 'violated'} ({delay_txt}) -> {verdict}"
        )

    passing = [ev for ev in ordered if ev.estimate_ok and ev.warning_ok]
    chosen: PolicyEvaluation | None = None
    if passing:
        chosen = min(passing, key=lambda e: (e.max_htc_deviation, e.max_theta_deviation, e.profile_name))
        rationale.append(
            f"adjudication: selected '{chosen.profile_name}' — both acceptance criteria met "
            f"with minimal heat-transfer deviation"
        )
    else:
        rationale.append("adjudication: no candidate satisfies both acceptance criteria")

    record_payload = {
        "rule_version": rule_version,
        "chosen_profile": chosen.profile_name if chosen else None,
        "tolerances": {
            "htc": estimate_tolerance_htc,
            "theta": estimate_tolerance_theta,
            "warning_delay": warning_delay_budget,
        },
        "ungoverned": {
            "max_htc_deviation": ungoverned_max_htc_deviation,
            "max_theta_deviation": ungoverned_max_theta_deviation,
        },
        "evaluations": [e.to_dict() for e in ordered],
        "rationale": rationale,
    }
    return AdjudicationRecord(
        rule_version=rule_version,
        chosen_profile=chosen.profile_name if chosen else None,
        all_criteria_met=chosen is not None,
        estimate_tolerance_htc=estimate_tolerance_htc,
        estimate_tolerance_theta=estimate_tolerance_theta,
        warning_delay_budget=warning_delay_budget,
        ungoverned_max_htc_deviation=ungoverned_max_htc_deviation,
        ungoverned_max_theta_deviation=ungoverned_max_theta_deviation,
        evaluations=ordered,
        rationale=tuple(rationale),
        record_digest=_record_digest(record_payload),
        created_ts=created_ts,
    )
