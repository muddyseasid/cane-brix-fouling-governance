from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .brix_invariant_bench import BrixInvariantBench, generate_synthetic_stream
from .calandria_merge import CalandriaMerger, ScaledMomentTuple
from .evap_version_db import EvapVersionStore, RuleVersion
from .fouling_grad_sched import FoulingGradScheduler
from .invert_bias_gate import InvertBiasGate
from .pan_stream_loader import PanReading, PanStreamLoader
from .syrup_brix_norm import SyrupBrixNormalizer


@dataclass(frozen=True)
class BatchAlignmentReceipt:
    """Structured result emitted for each aligned evaporator sampling batch."""

    batch_key: str
    rule_version: str
    lock_rev: int
    is_duplicate: bool
    watermark_ts: float
    active_count: int
    masked_count: int
    isolated_count: int
    future_fenced_count: int
    global_fouling_grad: float
    theta_by_effect: dict[str, float]
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "lock_rev": self.lock_rev,
            "is_duplicate": self.is_duplicate,
            "watermark_ts": self.watermark_ts,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "isolated_count": self.isolated_count,
            "future_fenced_count": self.future_fenced_count,
            "global_fouling_grad": round(self.global_fouling_grad, 12),
            "theta_by_effect": {k: round(v, 12) for k, v in sorted(self.theta_by_effect.items())},
            "digest": self.digest,
        }


class EvaporatorOrchestrator:
    """End-to-end coordinator propagating rule versions across all seven evaporator modules."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = EvapVersionStore(db_path)
        active = self._store.get_active_version()
        self._loader = PanStreamLoader()
        self._normalizer = SyrupBrixNormalizer(active)
        self._gate = InvertBiasGate(active)
        self._merger = CalandriaMerger(active)
        self._scheduler = FoulingGradScheduler(active)
        self._hydrate_active_snapshot(active)

    @property
    def store(self) -> EvapVersionStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _hydrate_active_snapshot(self, rule: RuleVersion) -> None:
        snap = self._store.get_latest_snapshot(rule.version_id)
        if snap is not None:
            self._merger.restore_from_snapshot(rule, snap.effect_states)
            self._scheduler.restore_version_theta(rule, snap.theta_by_effect)
        else:
            self._merger.switch_rule(rule)
            self._scheduler.switch_rule(rule, clear_pending=True)

    def _propagate_rule(self, rule: RuleVersion) -> None:
        """Propagate an active RuleVersion across normalizer, gate, merger, and scheduler."""
        self._normalizer.update_rule(rule)
        self._gate.update_rule(rule)
        self._merger.switch_rule(rule)
        self._scheduler.switch_rule(rule, clear_pending=True)

    def register_and_activate_rule(
        self,
        rule: RuleVersion,
        expected_lock_rev: int | None = None,
    ) -> RuleVersion:
        activated = self._store.register_version(
            rule,
            activate=True,
            expected_lock_rev=expected_lock_rev,
        )
        self._propagate_rule(activated)
        return activated

    def submit_batch(
        self,
        batch_key: str,
        raw_readings: Iterable[PanReading | dict[str, Any]],
        watermark_ts: float | None = None,
        expected_lock_rev: int | None = None,
    ) -> BatchAlignmentReceipt:
        """Align, gate, merge, step, and persist one evaporator batch idempotently."""
        active = self._store.get_active_version()
        lock_rev = active.lock_rev if expected_lock_rev is None else expected_lock_rev

        existing = self._store.get_batch(batch_key)
        if existing is not None:
            snap = self._store.get_latest_snapshot(existing.rule_version)
            theta = snap.theta_by_effect if snap else self._scheduler.current_state().theta_by_effect
            return BatchAlignmentReceipt(
                batch_key=existing.batch_key,
                rule_version=existing.rule_version,
                lock_rev=active.lock_rev,
                is_duplicate=True,
                watermark_ts=existing.watermark_ts,
                active_count=existing.active_count,
                masked_count=existing.masked_count,
                isolated_count=0,
                future_fenced_count=0,
                global_fouling_grad=self._merger.global_weighted_gradient(),
                theta_by_effect=theta,
                digest=existing.digest,
            )

        if self._merger.rule.version_id != active.version_id:
            self._propagate_rule(active)
            self._hydrate_active_snapshot(active)

        window = self._loader.ingest_batch(batch_key, raw_readings, watermark_ts=watermark_ts)
        norm_res = self._normalizer.normalize_window(window)
        gate_rep = self._gate.evaluate_window(window)
        delta_map = self._merger.build_batch_delta(norm_res, gate_rep)

        prev_raw_backup = self._merger.export_raw_tuples()
        prev_theta_backup = self._scheduler.current_state().theta_by_effect

        merged_states = self._merger.apply_delta(delta_map)
        step_res = self._scheduler.compute_aligned_theta(merged_states)
        delta_payload = {eff: tup.to_dict() for eff, tup in sorted(delta_map.items())}
        raw_states = self._merger.export_raw_tuples()

        try:
            entry, snap = self._store.commit_batch_and_snapshot(
                batch_key=batch_key,
                rule_version=active.version_id,
                expected_lock_rev=lock_rev,
                watermark_ts=window.watermark_ts,
                active_count=window.report.active_count,
                masked_count=window.report.total_masked,
                delta_payload=delta_payload,
                effect_states=raw_states,
                theta_by_effect=step_res.theta_by_effect,
            )
        except Exception:
            self._merger.restore_from_snapshot(active, prev_raw_backup)
            self._scheduler.restore_version_theta(active, prev_theta_backup)
            raise

        return BatchAlignmentReceipt(
            batch_key=entry.batch_key,
            rule_version=entry.rule_version,
            lock_rev=snap.lock_rev,
            is_duplicate=entry.is_duplicate,
            watermark_ts=entry.watermark_ts,
            active_count=entry.active_count,
            masked_count=entry.masked_count,
            isolated_count=gate_rep.isolated_count,
            future_fenced_count=window.report.future_fenced,
            global_fouling_grad=self._merger.global_weighted_gradient(merged_states.values()),
            theta_by_effect=step_res.theta_by_effect,
            digest=entry.digest,
        )

    def retract_batch(self, batch_key: str, expected_lock_rev: int | None = None) -> dict[str, Any]:
        """Retract a late or faulty committed batch via exact integer delta subtraction."""
        active = self._store.get_active_version()
        lock_rev = active.lock_rev if expected_lock_rev is None else expected_lock_rev
        entry = self._store.get_batch(batch_key)
        if entry is None:
            raise ValueError(f"Unknown batch_key: {batch_key}")
        if entry.status == "RETRACTED":
            return {
                "batch_key": batch_key,
                "rule_version": entry.rule_version,
                "already_retracted": True,
                "lock_rev": active.lock_rev,
                "theta_by_effect": self._scheduler.current_state().theta_by_effect,
            }
        delta_tuples = {
            eff: ScaledMomentTuple.from_dict(raw)
            for eff, raw in sorted(entry.delta_payload.items())
        }
        prev_raw = self._merger.export_raw_tuples()
        prev_theta = self._scheduler.current_state().theta_by_effect
        merged_states = self._merger.retract_delta(delta_tuples)
        step_res = self._scheduler.compute_aligned_theta(merged_states)
        try:
            res = self._store.mark_batch_retracted(
                batch_key=batch_key,
                expected_lock_rev=lock_rev,
                updated_effect_states=self._merger.export_raw_tuples(),
                updated_theta=step_res.theta_by_effect,
            )
        except Exception:
            self._merger.restore_from_snapshot(active, prev_raw)
            self._scheduler.restore_version_theta(active, prev_theta)
            raise
        return {
            "batch_key": res.batch_key,
            "rule_version": res.rule_version,
            "already_retracted": res.already_retracted,
            "lock_rev": res.new_lock_rev,
            "theta_by_effect": step_res.theta_by_effect,
        }

    def rollback_version(
        self,
        target_version_id: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Roll back active rule version, restoring its clean snapshot and isolating stale state."""
        res = self._store.rollback_to_version(target_version_id, expected_lock_rev=expected_lock_rev)
        self._propagate_rule(res.active_version)
        self._hydrate_active_snapshot(res.active_version)
        return {
            "previous_version": res.previous_version,
            "active_version": res.active_version.version_id,
            "lock_rev": res.active_version.lock_rev,
            "isolated_stale_batches": res.isolated_stale_batches,
            "restored_snapshot_id": res.restored_snapshot.snapshot_id if res.restored_snapshot else None,
            "theta_by_effect": self._scheduler.current_state().theta_by_effect,
        }

    def get_status(self) -> dict[str, Any]:
        active = self._store.get_active_version()
        states = self._merger.snapshot_merged_states()
        ledger = self._store.list_ledger(active.version_id)
        committed = sum(1 for row in ledger if row.status == "COMMITTED")
        retracted = sum(1 for row in ledger if row.status == "RETRACTED")
        latest_snap = self._store.get_latest_snapshot(active.version_id)
        return {
            "active_version": active.to_dict(),
            "high_watermark": self._loader.high_watermark,
            "committed_batches": committed,
            "retracted_batches": retracted,
            "effects": {eff: st.to_dict() for eff, st in sorted(states.items())},
            "theta_by_effect": self._scheduler.current_state().theta_by_effect,
            "global_fouling_grad": self._merger.global_weighted_gradient(states.values()),
            "latest_digest": latest_snap.digest if latest_snap else "",
        }

    def run_reconcile(self, sample_count: int = 60, seed: int = 9904) -> dict[str, Any]:
        """Run live cross-split parity check under the active rule version."""
        active = self._store.get_active_version()
        bench = BrixInvariantBench(active)
        rows = generate_synthetic_stream(count=sample_count, seed=seed, include_faults=True)
        report = bench.run_parity_suite(rows)
        return report.to_dict()

    def run_fault_replay(self, sample_count: int = 75) -> dict[str, Any]:
        """Execute parity check plus high-offset stress, version switch, retraction, and rollback."""
        active = self._store.get_active_version()
        bench = BrixInvariantBench(active)
        base_rows = generate_synthetic_stream(count=sample_count, seed=9904, include_faults=True)
        base_parity = bench.run_parity_suite(base_rows)

        offset_rows = generate_synthetic_stream(
            count=30, seed=19904, include_faults=False, offset_shift=1e7
        )
        offset_parity = bench.run_parity_suite(offset_rows)

        r1 = self.submit_batch("replay-b1", base_rows[:30])
        r2 = self.submit_batch("replay-b2", base_rows[30:55])
        retract_res = self.retract_batch("replay-b2")

        v2 = RuleVersion(
            version_id="evap-r2-canary",
            brix_anchor=66.5,
            htc_anchor=2350.0,
            fouling_lr=0.11,
            decay_factor=0.03,
            clip_norm=3.8,
            invert_spike_limit=2.6,
        )
        self.register_and_activate_rule(v2)
        v2_receipt = self.submit_batch("replay-v2-b1", base_rows[55:])
        rb = self.rollback_version(active.version_id)

        return {
            "base_parity": base_parity.to_dict(),
            "high_offset_parity": offset_parity.to_dict(),
            "committed_b1_digest": r1.digest,
            "committed_b2_digest": r2.digest,
            "retracted_b2": retract_res,
            "canary_v2_version": v2_receipt.rule_version,
            "rollback": rb,
            "all_checks_passed": base_parity.all_passed and offset_parity.all_passed and rb["active_version"] == active.version_id,
        }

    def run_demo(self, sample_count: int = 80) -> dict[str, Any]:
        """Run full synthetic evaporator alignment demo returning structured JSON diagnostics."""
        rows = generate_synthetic_stream(count=sample_count, seed=9904, include_faults=True)
        wm = rows[-5].event_ts
        r1 = self.submit_batch("demo-micro-1", rows[:40], watermark_ts=wm)
        r2 = self.submit_batch("demo-micro-2", rows[40:], watermark_ts=wm)
        reconcile = self.run_reconcile(sample_count=sample_count, seed=9904)
        status = self.get_status()
        return {
            "project": "cane_brix_accum",
            "active_rule_version": status["active_version"]["version_id"],
            "batches": [r1.to_dict(), r2.to_dict()],
            "isolated_total": r1.isolated_count + r2.isolated_count,
            "masked_total": r1.masked_count + r2.masked_count,
            "future_fenced_total": r1.future_fenced_count + r2.future_fenced_count,
            "high_watermark": status["high_watermark"],
            "parity_max_delta": reconcile["max_overall_delta"],
            "parity_all_passed": reconcile["all_passed"],
            "checkpoint_digest": status["latest_digest"],
            "theta_by_effect": status["theta_by_effect"],
        }
