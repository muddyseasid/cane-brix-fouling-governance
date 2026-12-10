from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from cane_brix_accum.brix_invariant_bench import (
    BrixInvariantBench,
    generate_governance_calibration_stream,
    generate_synthetic_stream,
)
from cane_brix_accum.brix_invariant_bench.api import _run_governed_pipeline
from cane_brix_accum.cli import run_cli_command
from cane_brix_accum.evap_version_db import RuleVersion
from cane_brix_accum.http_api import EvaporatorRouter
from cane_brix_accum.invert_bias_gate import InvertBiasGate
from cane_brix_accum.orchestrator import EvaporatorOrchestrator
from cane_brix_accum.pan_stream_loader import PanReading, PanStreamLoader
from cane_brix_accum.tube_governance import (
    TubeGovernance,
    default_suppression_profiles,
    profile_by_name,
)


def _balanced():
    return profile_by_name("balanced")


class TestPersistentAnomalyGovernance(unittest.TestCase):
    """持续异常管束不再扭曲传热与结垢估值。"""

    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="gov-r1")

    def test_persistent_anomaly_no_longer_distorts_heat_transfer_or_fouling(self) -> None:
        clean, anomalous = generate_governance_calibration_stream(count=150)
        wm = max(r.event_ts for r in anomalous)
        base_states, base_theta, _ = _run_governed_pipeline(clean, self.rule, None, wm)
        ung_states, ung_theta, _ = _run_governed_pipeline(anomalous, self.rule, None, wm)
        gov_states, gov_theta, governance = _run_governed_pipeline(
            anomalous, self.rule, _balanced(), wm
        )
        self.assertIsNotNone(governance)

        def max_dev(states_a, states_b, attr):
            return max(abs(getattr(states_a[e], attr) - getattr(states_b[e], attr)) for e in states_a)

        ung_htc = max_dev(base_states, ung_states, "htc_mean")
        gov_htc = max_dev(base_states, gov_states, "htc_mean")
        ung_theta = max(abs(base_theta[e] - ung_theta[e]) for e in base_theta)
        gov_theta_dev = max(abs(base_theta[e] - gov_theta[e]) for e in base_theta)

        # 未治理：持续异常管束显著扭曲传热与结垢估值
        self.assertGreater(ung_htc, 300.0)
        self.assertGreater(ung_theta, 0.008)
        # 治理后：估值回到基准容差内，且远优于未治理
        self.assertLessEqual(gov_htc, 120.0)
        self.assertLessEqual(gov_theta_dev, 0.008)
        self.assertLessEqual(gov_htc, ung_htc / 4.0)
        self.assertLessEqual(gov_theta_dev, ung_theta / 4.0)
        # 异常管束被压制且酸解预警及时联动
        self.assertEqual(governance.suppressed_shards(), ("tube-b",))
        warnings = governance.warnings()
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].tube_shard_id, "tube-b")
        self.assertLessEqual(warnings[0].delay_readings, 6)

    def test_degenerate_split_batches_align_with_whole_batch(self) -> None:
        """高底噪、洗罐空批、零波动流：治理下拆批与整批严格对齐。"""
        bench = BrixInvariantBench(self.rule)
        report = bench.run_governance_parity_suite(tolerance=1e-12)
        self.assertTrue(report.all_passed)
        scenarios = {c.scenario for c in report.cases}
        self.assertEqual(
            scenarios,
            {"high_baseline_noise", "washout_empty_batches", "zero_variance_constant"},
        )
        for case in report.cases:
            self.assertEqual(case.max_split_delta, 0.0)
            self.assertEqual(case.max_noop_delta, 0.0)
            self.assertGreater(case.active_count, 0)

    def test_masked_only_window_leaves_governance_untouched(self) -> None:
        loader = PanStreamLoader()
        rows = [
            PanReading("m-wash", "E1", "tube-a", 50.0, 65.0, 160.0, 2300.0, 2.9, True, False),
            PanReading("m-pad", "E2", "tube-b", 60.0, 65.0, 160.0, 2300.0, 2.9, False, True),
            PanReading("m-sentinel", "E3", "tube-c", 70.0, -999.0, 160.0, 2300.0, 2.9),
            PanReading("m-future", "E4", "tube-d", 500.0, 65.0, 160.0, 2300.0, 2.9),
        ]
        win = loader.ingest_batch("masked", rows, watermark_ts=100.0)
        gov = TubeGovernance(self.rule)
        rep = gov.observe_window(win)
        self.assertEqual(rep.weights_by_reading, {})
        self.assertEqual(gov.export_state()["shards"], {})
        self.assertEqual(gov.warnings(), ())

    def test_acute_spikes_stay_with_gate_and_do_not_suppress_shard(self) -> None:
        loader = PanStreamLoader()
        gate = InvertBiasGate(self.rule)
        rows = [
            PanReading(f"spk-{i}", "E1", "tube-c", 100.0 + i, 65.0, 160.0, 2300.0, 5.4)
            for i in range(6)
        ]
        win = loader.ingest_batch("spikes", rows, watermark_ts=999.0)
        gate_rep = gate.evaluate_window(win)
        self.assertEqual(len(gate_rep.alerts), 6)
        gov = TubeGovernance(self.rule)
        rep = gov.observe_window(win, {a.reading_id for a in gate_rep.alerts})
        self.assertEqual(rep.weights_by_reading, {})
        self.assertEqual(gov.suppressed_shards(), ())
        self.assertEqual(gov.export_state()["shards"], {})

    def test_governance_replay_is_deterministic(self) -> None:
        _, anomalous = generate_governance_calibration_stream(count=60)

        def run_once() -> dict:
            loader = PanStreamLoader()
            gate = InvertBiasGate(self.rule)
            gov = TubeGovernance(self.rule)
            for idx in range(0, len(anomalous), 12):
                win = loader.ingest_batch(f"rp-{idx}", anomalous[idx : idx + 12])
                gate_rep = gate.evaluate_window(win)
                gov.observe_window(win, {a.reading_id for a in gate_rep.alerts})
            return gov.export_state()

        self.assertEqual(run_once(), run_once())


class TestConcurrencyAndResume(unittest.TestCase):
    """多批并发重放与断流续跑对账一致。"""

    def test_concurrent_replay_and_resume_reconcile_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "evap.db"
            _, anomalous = generate_governance_calibration_stream(count=96)
            chunks = [anomalous[i : i + 16] for i in range(0, 96, 16)]

            orch = EvaporatorOrchestrator(db_file)
            receipts: list[dict] = []
            errors: list[BaseException] = []

            def storm_worker() -> None:
                try:
                    for i, chunk in enumerate(chunks):
                        receipts.append(orch.submit_batch(f"storm-{i}", chunk).to_dict())
                except BaseException as exc:  # pragma: no cover - surfaced by assertion
                    errors.append(exc)

            threads = [threading.Thread(target=storm_worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(receipts), 24)
            for key in {f"storm-{i}" for i in range(6)}:
                group = [r for r in receipts if r["batch_key"] == key]
                self.assertEqual(len(group), 4)
                self.assertEqual(sum(1 for r in group if not r["is_duplicate"]), 1)
                self.assertEqual(len({r["digest"] for r in group}), 1)
            status = orch.get_status()
            self.assertEqual(status["committed_batches"], 6)
            self.assertEqual(status["governance"]["suppressed_shards"], ["tube-b"])
            self.assertEqual(len(status["governance"]["warnings"]), 1)
            gov_export = orch.governance.export_state()
            effects_before = status["effects"]
            theta_before = status["theta_by_effect"]
            orch.close()

            # 断流续跑：重开后治理状态、效罐矩与 theta 与断流前完全一致
            resumed = EvaporatorOrchestrator(db_file)
            self.assertEqual(resumed.governance.export_state(), gov_export)
            resumed_status = resumed.get_status()
            self.assertEqual(resumed_status["effects"], effects_before)
            self.assertEqual(resumed_status["theta_by_effect"], theta_before)
            resumed.submit_batch("post-resume-0", generate_synthetic_stream(16, seed=5150, include_faults=False))
            recon = resumed.run_governance_reconcile()
            self.assertTrue(recon["state_roundtrip_ok"])
            self.assertTrue(recon["all_consistent"])
            resumed.close()

    def test_concurrent_distinct_healthy_batches_match_sequential_state(self) -> None:
        rows = generate_synthetic_stream(count=48, seed=777, include_faults=False)
        chunks = [rows[i : i + 4] for i in range(0, 48, 4)]

        sequential = EvaporatorOrchestrator(":memory:")
        concurrent = EvaporatorOrchestrator(":memory:")
        try:
            for i, chunk in enumerate(chunks):
                sequential.submit_batch(f"par-{i}", chunk)

            def worker(indices: list[int]) -> None:
                for i in indices:
                    concurrent.submit_batch(f"par-{i}", chunks[i])

            threads = [
                threading.Thread(target=worker, args=(list(range(i, 12, 4)),)) for i in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            seq_status = sequential.get_status()
            con_status = concurrent.get_status()
            self.assertEqual(con_status["committed_batches"], 12)
            self.assertEqual(con_status["effects"], seq_status["effects"])
            self.assertEqual(con_status["theta_by_effect"], seq_status["theta_by_effect"])
            self.assertEqual(con_status["global_fouling_grad"], seq_status["global_fouling_grad"])
        finally:
            sequential.close()
            concurrent.close()


class TestOverheadBudget(unittest.TestCase):
    """制糖评估时延不劣化，蒸发内存守原预算。"""

    def test_governance_latency_and_memory_within_budget(self) -> None:
        bench = BrixInvariantBench(RuleVersion(version_id="gov-bench-r1"))
        report = bench.run_governance_overhead_bench(item_counts=(160, 320), batch_size=20)
        self.assertTrue(report.latency_within_budget)
        self.assertTrue(report.memory_within_budget)
        self.assertLess(report.max_mem_ratio, 1.5)
        for point in report.governed_points:
            self.assertEqual(point.accumulator_effects, 5)
            self.assertGreater(point.throughput_items_per_sec, 0.0)


class TestAdjudicationEvidence(unittest.TestCase):
    """强压延误酸解预警、轻压偏估值，系统裁定并留据。"""

    def test_adjudication_resolves_tradeoff_and_persists_evidence(self) -> None:
        orch = EvaporatorOrchestrator(":memory:")
        try:
            record = orch.run_governance_adjudication()
            self.assertTrue(record["all_criteria_met"])
            self.assertEqual(record["chosen_profile"], "balanced")
            evals = {e["profile_name"]: e for e in record["evaluations"]}
            # 强压：估值达标但酸解预警延误
            self.assertTrue(evals["strong"]["estimate_ok"])
            self.assertFalse(evals["strong"]["warning_ok"])
            self.assertGreater(evals["strong"]["max_warning_delay_readings"], 6.0)
            # 轻压：预警及时但估值偏离
            self.assertTrue(evals["light"]["warning_ok"])
            self.assertFalse(evals["light"]["estimate_ok"])
            self.assertGreater(evals["light"]["max_htc_deviation"], record["estimate_tolerance_htc"])
            # 均衡：两项验收同时达标
            self.assertTrue(evals["balanced"]["estimate_ok"])
            self.assertTrue(evals["balanced"]["warning_ok"])
            # 未治理扭曲幅度的留据
            self.assertGreater(record["ungoverned_max_htc_deviation"], record["estimate_tolerance_htc"])
            rationale = " ".join(record["rationale"])
            self.assertIn("strong", rationale)
            self.assertIn("light", rationale)
            # 裁定留据已幂等落盘，且治理组件切换到裁定策略
            persisted = orch.store.get_latest_adjudication("evap-r1")
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted["record"]["record_digest"], record["record_digest"])
            self.assertEqual(orch.governance.profile.name, "balanced")

            router = EvaporatorRouter(orch)
            s_get, body_get = router.dispatch("GET", "/api/v1/evaporator/governance")
            self.assertEqual(s_get, 200)
            self.assertEqual(
                body_get["adjudication"]["record"]["record_digest"], record["record_digest"]
            )
            self.assertIn("alert_fouling_linkage", body_get)
            s_post, body_post = router.dispatch("POST", "/api/v1/evaporator/governance/adjudicate", b"{}")
            self.assertEqual(s_post, 200)
            self.assertTrue(body_post["all_criteria_met"])
            self.assertTrue(body_post["persistence"]["is_duplicate"])
        finally:
            orch.close()

    def test_cli_govern_passes_both_acceptance_criteria(self) -> None:
        code, payload = run_cli_command(["govern"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["adjudication"]["all_criteria_met"])
        self.assertEqual(payload["adjudication"]["chosen_profile"], "balanced")
        self.assertTrue(payload["reconcile"]["all_consistent"])
        self.assertTrue(payload["reconcile"]["state_roundtrip_ok"])

    def test_all_candidate_profiles_are_evaluated(self) -> None:
        names = {p.name for p in default_suppression_profiles()}
        self.assertEqual(names, {"light", "balanced", "strong"})
        bench = BrixInvariantBench(RuleVersion(version_id="gov-prof-r1"))
        record = bench.run_governance_adjudication(count=150)
        self.assertEqual({e.profile_name for e in record.evaluations}, names)


if __name__ == "__main__":
    unittest.main()
