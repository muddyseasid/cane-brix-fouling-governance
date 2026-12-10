from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cane_brix_accum.evap_version_db import (
    BatchNotFoundError,
    EvapVersionStore,
    OptimisticLockError,
    RuleVersion,
    VersionNotFoundError,
)


class TestEvapVersionDB(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EvapVersionStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_default_active_version_bootstrapped(self) -> None:
        active = self.store.get_active_version()
        self.assertEqual(active.version_id, "evap-r1")
        self.assertTrue(active.is_active)
        self.assertEqual(active.lock_rev, 1)

    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "evap.db"
            disk_store = EvapVersionStore(db_file)
            try:
                mode = disk_store._conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                disk_store.close()

    def test_idempotent_batch_commit_deduplicates_duplicate_key(self) -> None:
        active = self.store.get_active_version()
        e1, s1 = self.store.commit_batch_and_snapshot(
            batch_key="batch-001",
            rule_version=active.version_id,
            expected_lock_rev=active.lock_rev,
            watermark_ts=100.0,
            active_count=10,
            masked_count=2,
            delta_payload={"E1": {"count": 10}},
            effect_states={"E1": {"count": 10}},
            theta_by_effect={"E1": 0.21},
        )
        self.assertFalse(e1.is_duplicate)
        self.assertEqual(s1.lock_rev, 2)

        e2, s2 = self.store.commit_batch_and_snapshot(
            batch_key="batch-001",
            rule_version=active.version_id,
            expected_lock_rev=active.lock_rev,
            watermark_ts=100.0,
            active_count=10,
            masked_count=2,
            delta_payload={"E1": {"count": 10}},
            effect_states={"E1": {"count": 10}},
            theta_by_effect={"E1": 0.21},
        )
        self.assertTrue(e2.is_duplicate)
        self.assertEqual(e1.digest, e2.digest)
        self.assertEqual(s2.snapshot_id, s1.snapshot_id)

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        active = self.store.get_active_version()
        self.store.commit_batch_and_snapshot(
            batch_key="batch-a",
            rule_version=active.version_id,
            expected_lock_rev=1,
            watermark_ts=10.0,
            active_count=4,
            masked_count=0,
            delta_payload={},
            effect_states={},
            theta_by_effect={"E1": 0.16},
        )
        with self.assertRaises(OptimisticLockError):
            self.store.commit_batch_and_snapshot(
                batch_key="batch-b",
                rule_version=active.version_id,
                expected_lock_rev=1,
                watermark_ts=20.0,
                active_count=4,
                masked_count=0,
                delta_payload={},
                effect_states={},
                theta_by_effect={"E1": 0.17},
            )

    def test_retract_batch_updates_status_and_snapshot_idempotently(self) -> None:
        self.store.commit_batch_and_snapshot(
            batch_key="late-01",
            rule_version="evap-r1",
            expected_lock_rev=1,
            watermark_ts=50.0,
            active_count=5,
            masked_count=1,
            delta_payload={"E1": {"count": 5}},
            effect_states={"E1": {"count": 5}},
            theta_by_effect={"E1": 0.25},
        )
        res = self.store.mark_batch_retracted(
            batch_key="late-01",
            expected_lock_rev=2,
            updated_effect_states={},
            updated_theta={"E1": 0.15},
        )
        self.assertFalse(res.already_retracted)
        self.assertEqual(res.new_lock_rev, 3)
        self.assertEqual(self.store.get_batch("late-01").status, "RETRACTED")

        res_dup = self.store.mark_batch_retracted(
            batch_key="late-01",
            expected_lock_rev=3,
            updated_effect_states={},
            updated_theta={"E1": 0.15},
        )
        self.assertTrue(res_dup.already_retracted)

    def test_version_switch_and_rollback_isolates_stale_batches(self) -> None:
        self.store.commit_batch_and_snapshot(
            batch_key="r1-b1",
            rule_version="evap-r1",
            expected_lock_rev=1,
            watermark_ts=10.0,
            active_count=5,
            masked_count=0,
            delta_payload={},
            effect_states={"E1": {"count": 5}},
            theta_by_effect={"E1": 0.19},
        )
        r2 = self.store.register_version(RuleVersion(version_id="evap-r2", fouling_lr=0.14), activate=True)
        self.store.commit_batch_and_snapshot(
            batch_key="r2-b1",
            rule_version=r2.version_id,
            expected_lock_rev=r2.lock_rev,
            watermark_ts=20.0,
            active_count=8,
            masked_count=0,
            delta_payload={},
            effect_states={"E1": {"count": 8}},
            theta_by_effect={"E1": 0.88},
        )
        rb = self.store.rollback_to_version("evap-r1")
        self.assertEqual(rb.previous_version, "evap-r2")
        self.assertEqual(rb.active_version.version_id, "evap-r1")
        self.assertEqual(rb.isolated_stale_batches, 1)
        self.assertIsNotNone(rb.restored_snapshot)
        self.assertEqual(rb.restored_snapshot.theta_by_effect, {"E1": 0.19})

    def test_unknown_version_and_batch_raise_specific_errors(self) -> None:
        with self.assertRaises(VersionNotFoundError):
            self.store.rollback_to_version("missing-v99")
        with self.assertRaises(BatchNotFoundError):
            self.store.mark_batch_retracted("missing-batch", 1, {}, {})


if __name__ == "__main__":
    unittest.main()
