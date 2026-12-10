from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .types import (
    BatchLedgerEntry,
    BatchNotFoundError,
    FoulingSnapshot,
    OptimisticLockError,
    RetractionResult,
    RollbackResult,
    RuleVersion,
    VersionNotFoundError,
)


def default_rule_version(version_id: str = "evap-r1") -> RuleVersion:
    return RuleVersion(version_id=version_id, created_ts=time.time())


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS evap_rule_versions (
    version_id TEXT PRIMARY KEY, brix_anchor REAL NOT NULL, htc_anchor REAL NOT NULL,
    fouling_lr REAL NOT NULL, decay_factor REAL NOT NULL, clip_norm REAL NOT NULL,
    brix_weight REAL NOT NULL, htc_weight REAL NOT NULL, invert_spike_limit REAL NOT NULL,
    std_floor REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0,
    lock_rev INTEGER NOT NULL DEFAULT 1, created_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS pan_ledger (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, watermark_ts REAL NOT NULL,
    active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, status TEXT NOT NULL,
    delta_json TEXT NOT NULL, digest TEXT NOT NULL, created_ts REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES evap_rule_versions(version_id)
);
CREATE TABLE IF NOT EXISTS fouling_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL,
    lock_rev INTEGER NOT NULL, effect_states_json TEXT NOT NULL, theta_json TEXT NOT NULL,
    digest TEXT NOT NULL, created_ts REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES evap_rule_versions(version_id)
);
CREATE TABLE IF NOT EXISTS governance_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL,
    lock_rev INTEGER NOT NULL, governance_json TEXT NOT NULL,
    digest TEXT NOT NULL, created_ts REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES evap_rule_versions(version_id)
);
CREATE TABLE IF NOT EXISTS governance_adjudications (
    adjudication_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL,
    record_json TEXT NOT NULL, digest TEXT NOT NULL, created_ts REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES evap_rule_versions(version_id)
);
"""


class EvapVersionStore:
    """SQLite WAL rule-version, idempotent batch ledger, and snapshot repository."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA_SQL)
        with self._lock:
            if self._conn.execute("SELECT 1 FROM evap_rule_versions LIMIT 1").fetchone() is None:
                self.register_version(default_rule_version(), activate=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_rule(self, r: sqlite3.Row) -> RuleVersion:
        return RuleVersion(
            version_id=str(r["version_id"]), brix_anchor=float(r["brix_anchor"]),
            htc_anchor=float(r["htc_anchor"]), fouling_lr=float(r["fouling_lr"]),
            decay_factor=float(r["decay_factor"]), clip_norm=float(r["clip_norm"]),
            brix_weight=float(r["brix_weight"]), htc_weight=float(r["htc_weight"]),
            invert_spike_limit=float(r["invert_spike_limit"]), std_floor=float(r["std_floor"]),
            is_active=bool(r["is_active"]), lock_rev=int(r["lock_rev"]), created_ts=float(r["created_ts"]),
        )

    def _row_to_entry(self, r: sqlite3.Row, is_duplicate: bool = False) -> BatchLedgerEntry:
        return BatchLedgerEntry(
            batch_key=str(r["batch_key"]), rule_version=str(r["rule_version"]),
            watermark_ts=float(r["watermark_ts"]), active_count=int(r["active_count"]),
            masked_count=int(r["masked_count"]), status=str(r["status"]),
            delta_payload=json.loads(r["delta_json"]), digest=str(r["digest"]),
            created_ts=float(r["created_ts"]), is_duplicate=is_duplicate,
        )

    def _row_to_snapshot(self, r: sqlite3.Row) -> FoulingSnapshot:
        return FoulingSnapshot(
            snapshot_id=int(r["snapshot_id"]), rule_version=str(r["rule_version"]),
            lock_rev=int(r["lock_rev"]), effect_states=json.loads(r["effect_states_json"]),
            theta_by_effect=json.loads(r["theta_json"]), digest=str(r["digest"]),
            created_ts=float(r["created_ts"]),
        )

    def get_active_version(self) -> RuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evap_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise VersionNotFoundError("No active evaporator rule version found")
            return self._row_to_rule(row)

    def get_version(self, version_id: str) -> RuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evap_rule_versions WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise VersionNotFoundError(f"Unknown rule version: {version_id}")
            return self._row_to_rule(row)

    def list_versions(self) -> list[RuleVersion]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM evap_rule_versions ORDER BY created_ts ASC, version_id ASC").fetchall()
            return [self._row_to_rule(r) for r in rows]

    def register_version(self, rule: RuleVersion, activate: bool = False, expected_lock_rev: int | None = None) -> RuleVersion:
        now = rule.created_ts if rule.created_ts > 0 else time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._conn.execute("SELECT version_id, lock_rev FROM evap_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
                if activate and expected_lock_rev is not None and active is not None and int(active["lock_rev"]) != expected_lock_rev:
                    raise OptimisticLockError(f"Expected lock_rev={expected_lock_rev}, found {active['lock_rev']}")
                next_rev = (int(active["lock_rev"]) + 1) if (activate and active is not None) else rule.lock_rev
                if activate:
                    self._conn.execute("UPDATE evap_rule_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO evap_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rule.version_id, rule.brix_anchor, rule.htc_anchor, rule.fouling_lr,
                        rule.decay_factor, rule.clip_norm, rule.brix_weight, rule.htc_weight,
                        rule.invert_spike_limit, rule.std_floor, 1 if activate else 0, next_rev, now,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_version(rule.version_id)

    def commit_batch_and_snapshot(
        self, *, batch_key: str, rule_version: str, expected_lock_rev: int,
        watermark_ts: float, active_count: int, masked_count: int,
        delta_payload: dict[str, Any], effect_states: dict[str, dict[str, Any]],
        theta_by_effect: dict[str, float],
        governance_payload: dict[str, Any] | None = None,
    ) -> tuple[BatchLedgerEntry, FoulingSnapshot]:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM pan_ledger WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    snap_row = self._conn.execute(
                        "SELECT * FROM fouling_snapshots WHERE rule_version = ? ORDER BY snapshot_id DESC LIMIT 1",
                        (existing["rule_version"],),
                    ).fetchone()
                    self._conn.execute("COMMIT")
                    entry = self._row_to_entry(existing, is_duplicate=True)
                    snap = self._row_to_snapshot(snap_row) if snap_row else FoulingSnapshot(
                        0, entry.rule_version, expected_lock_rev, effect_states, theta_by_effect, entry.digest, entry.created_ts
                    )
                    return entry, snap

                ver_row = self._conn.execute(
                    "SELECT is_active, lock_rev FROM evap_rule_versions WHERE version_id = ?", (rule_version,)
                ).fetchone()
                if ver_row is None:
                    raise VersionNotFoundError(f"Unknown rule version: {rule_version}")
                if not bool(ver_row["is_active"]):
                    raise OptimisticLockError(f"Rule version {rule_version} is no longer active")
                if int(ver_row["lock_rev"]) != expected_lock_rev:
                    raise OptimisticLockError(f"Stale lock_rev={expected_lock_rev}; current={ver_row['lock_rev']}")

                new_rev = expected_lock_rev + 1
                self._conn.execute("UPDATE evap_rule_versions SET lock_rev = ? WHERE version_id = ?", (new_rev, rule_version))
                digest = _canonical_digest({"batch_key": batch_key, "rule_version": rule_version, "delta": delta_payload, "theta": theta_by_effect})
                self._conn.execute(
                    "INSERT INTO pan_ledger VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                    (batch_key, rule_version, watermark_ts, active_count, masked_count, _dump_json(delta_payload), digest, now),
                )
                cur = self._conn.execute(
                    "INSERT INTO fouling_snapshots (rule_version, lock_rev, effect_states_json, theta_json, digest, created_ts) VALUES (?, ?, ?, ?, ?, ?)",
                    (rule_version, new_rev, _dump_json(effect_states), _dump_json(theta_by_effect), digest, now),
                )
                snap_id = int(cur.lastrowid)
                if governance_payload is not None:
                    gov_digest = _canonical_digest(
                        {"governance": governance_payload, "rule_version": rule_version, "lock_rev": new_rev}
                    )
                    self._conn.execute(
                        "INSERT INTO governance_snapshots (rule_version, lock_rev, governance_json, digest, created_ts) VALUES (?, ?, ?, ?, ?)",
                        (rule_version, new_rev, _dump_json(governance_payload), gov_digest, now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return (
                BatchLedgerEntry(batch_key, rule_version, watermark_ts, active_count, masked_count, "COMMITTED", delta_payload, digest, now, False),
                FoulingSnapshot(snap_id, rule_version, new_rev, effect_states, theta_by_effect, digest, now),
            )

    def get_latest_snapshot(self, rule_version: str | None = None) -> FoulingSnapshot | None:
        with self._lock:
            target = rule_version or self.get_active_version().version_id
            row = self._conn.execute(
                "SELECT * FROM fouling_snapshots WHERE rule_version = ? ORDER BY snapshot_id DESC LIMIT 1", (target,)
            ).fetchone()
            return self._row_to_snapshot(row) if row is not None else None

    def get_batch(self, batch_key: str) -> BatchLedgerEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pan_ledger WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_entry(row) if row is not None else None

    def list_ledger(self, rule_version: str | None = None) -> list[BatchLedgerEntry]:
        with self._lock:
            if rule_version is None:
                rows = self._conn.execute("SELECT * FROM pan_ledger ORDER BY created_ts ASC, batch_key ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM pan_ledger WHERE rule_version = ? ORDER BY created_ts ASC, batch_key ASC", (rule_version,)
                ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def mark_batch_retracted(
        self, batch_key: str, expected_lock_rev: int,
        updated_effect_states: dict[str, dict[str, Any]], updated_theta: dict[str, float],
        governance_payload: dict[str, Any] | None = None,
    ) -> RetractionResult:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM pan_ledger WHERE batch_key = ?", (batch_key,)).fetchone()
                if row is None:
                    raise BatchNotFoundError(f"Unknown batch_key for retraction: {batch_key}")
                rule_version = str(row["rule_version"])
                delta = json.loads(row["delta_json"])
                ver_row = self._conn.execute(
                    "SELECT lock_rev, is_active FROM evap_rule_versions WHERE version_id = ?", (rule_version,)
                ).fetchone()
                if ver_row is None or not bool(ver_row["is_active"]):
                    raise OptimisticLockError(f"Cannot retract batch under inactive version {rule_version}")
                if str(row["status"]) == "RETRACTED":
                    self._conn.execute("COMMIT")
                    return RetractionResult(batch_key, rule_version, delta, True, int(ver_row["lock_rev"]))
                if int(ver_row["lock_rev"]) != expected_lock_rev:
                    raise OptimisticLockError(f"Stale lock_rev={expected_lock_rev}; current={ver_row['lock_rev']}")
                new_rev = expected_lock_rev + 1
                self._conn.execute("UPDATE pan_ledger SET status = 'RETRACTED' WHERE batch_key = ?", (batch_key,))
                self._conn.execute("UPDATE evap_rule_versions SET lock_rev = ? WHERE version_id = ?", (new_rev, rule_version))
                digest = _canonical_digest({"retracted": batch_key, "rule_version": rule_version, "theta": updated_theta})
                self._conn.execute(
                    "INSERT INTO fouling_snapshots (rule_version, lock_rev, effect_states_json, theta_json, digest, created_ts) VALUES (?, ?, ?, ?, ?, ?)",
                    (rule_version, new_rev, _dump_json(updated_effect_states), _dump_json(updated_theta), digest, now),
                )
                if governance_payload is not None:
                    gov_digest = _canonical_digest(
                        {"governance": governance_payload, "rule_version": rule_version, "lock_rev": new_rev}
                    )
                    self._conn.execute(
                        "INSERT INTO governance_snapshots (rule_version, lock_rev, governance_json, digest, created_ts) VALUES (?, ?, ?, ?, ?)",
                        (rule_version, new_rev, _dump_json(governance_payload), gov_digest, now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return RetractionResult(batch_key, rule_version, delta, False, new_rev)

    def rollback_to_version(self, target_version_id: str, expected_lock_rev: int | None = None) -> RollbackResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute("SELECT version_id, lock_rev FROM evap_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
                if cur is None:
                    raise VersionNotFoundError("No active version available")
                prev_id = str(cur["version_id"])
                if expected_lock_rev is not None and int(cur["lock_rev"]) != expected_lock_rev:
                    raise OptimisticLockError(f"Rollback lock_rev mismatch: expected {expected_lock_rev}, current {cur['lock_rev']}")
                target = self._conn.execute("SELECT * FROM evap_rule_versions WHERE version_id = ?", (target_version_id,)).fetchone()
                if target is None:
                    raise VersionNotFoundError(f"Target rollback version does not exist: {target_version_id}")
                stale_cnt = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM pan_ledger WHERE rule_version = ? AND status = 'COMMITTED'", (prev_id,)
                ).fetchone()
                isolated = int(stale_cnt["cnt"]) if prev_id != target_version_id else 0
                next_rev = max(int(cur["lock_rev"]), int(target["lock_rev"])) + 1
                self._conn.execute("UPDATE evap_rule_versions SET is_active = 0")
                self._conn.execute("UPDATE evap_rule_versions SET is_active = 1, lock_rev = ? WHERE version_id = ?", (next_rev, target_version_id))
                snap_row = self._conn.execute(
                    "SELECT * FROM fouling_snapshots WHERE rule_version = ? ORDER BY snapshot_id DESC LIMIT 1", (target_version_id,)
                ).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return RollbackResult(prev_id, self.get_version(target_version_id), self._row_to_snapshot(snap_row) if snap_row else None, isolated)

    def get_latest_governance_state(self, rule_version: str | None = None) -> dict[str, Any] | None:
        """Return the newest persisted tube-governance payload for a rule version, if any."""
        with self._lock:
            target = rule_version or self.get_active_version().version_id
            row = self._conn.execute(
                "SELECT governance_json FROM governance_snapshots WHERE rule_version = ? ORDER BY snapshot_id DESC LIMIT 1",
                (target,),
            ).fetchone()
            return json.loads(row["governance_json"]) if row is not None else None

    def record_governance_adjudication(self, rule_version: str, record: dict[str, Any]) -> dict[str, Any]:
        """Persist an adjudication evidence record idempotently (digest deduplication)."""
        now = time.time()
        digest = _canonical_digest({"adjudication": record, "rule_version": rule_version})
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT adjudication_id, digest, created_ts FROM governance_adjudications WHERE rule_version = ? AND digest = ?",
                    (rule_version, digest),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return {
                        "adjudication_id": int(existing["adjudication_id"]),
                        "rule_version": rule_version,
                        "digest": str(existing["digest"]),
                        "created_ts": float(existing["created_ts"]),
                        "is_duplicate": True,
                    }
                cur = self._conn.execute(
                    "INSERT INTO governance_adjudications (rule_version, record_json, digest, created_ts) VALUES (?, ?, ?, ?)",
                    (rule_version, _dump_json(record), digest, now),
                )
                adjudication_id = int(cur.lastrowid)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return {
                "adjudication_id": adjudication_id,
                "rule_version": rule_version,
                "digest": digest,
                "created_ts": now,
                "is_duplicate": False,
            }

    def get_latest_adjudication(self, rule_version: str | None = None) -> dict[str, Any] | None:
        """Return the newest persisted adjudication evidence record, if any."""
        with self._lock:
            target = rule_version or self.get_active_version().version_id
            row = self._conn.execute(
                "SELECT adjudication_id, rule_version, record_json, digest, created_ts FROM governance_adjudications WHERE rule_version = ? ORDER BY adjudication_id DESC LIMIT 1",
                (target,),
            ).fetchone()
            if row is None:
                return None
            return {
                "adjudication_id": int(row["adjudication_id"]),
                "rule_version": str(row["rule_version"]),
                "record": json.loads(row["record_json"]),
                "digest": str(row["digest"]),
                "created_ts": float(row["created_ts"]),
            }
