from __future__ import annotations

import unittest

from cane_brix_accum.brix_invariant_bench import (
    BrixInvariantBench,
    generate_synthetic_stream,
)
from cane_brix_accum.evap_version_db import RuleVersion


class TestBrixInvariantBench(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="bench-r1")
        self.bench = BrixInvariantBench(self.rule)

    def test_synthetic_stream_is_deterministic_for_fixed_seed(self) -> None:
        s1 = generate_synthetic_stream(count=30, seed=9904, include_faults=True)
        s2 = generate_synthetic_stream(count=30, seed=9904, include_faults=True)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 30)

    def test_full_parity_suite_passes_within_strict_tolerance(self) -> None:
        rows = generate_synthetic_stream(count=55, seed=9904, include_faults=True)
        report = self.bench.run_parity_suite(rows, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_overall_delta, 1e-12)
        self.assertEqual(len(report.cases), 6)

    def test_high_offset_parity_suite_avoids_cancellation_drift(self) -> None:
        rows = generate_synthetic_stream(count=35, seed=19904, include_faults=False, offset_shift=1e8)
        report = self.bench.run_parity_suite(rows, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.max_overall_delta, 0.0)

    def test_causal_watermark_fence_parity_consistent_across_splits(self) -> None:
        rows = generate_synthetic_stream(count=40, seed=777, include_faults=True)
        mid_wm = rows[24].event_ts
        report = self.bench.run_parity_suite(rows, watermark_ts=mid_wm, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        for case in report.cases:
            self.assertGreater(case.active_count, 0)
            self.assertLessEqual(case.active_count, 25)

    def test_streaming_bench_reports_bounded_memory_and_positive_throughput(self) -> None:
        metrics = self.bench.run_streaming_bench(item_counts=(40, 120), batch_size=20)
        self.assertEqual(len(metrics.points), 2)
        self.assertTrue(metrics.linear_bounded)
        for pt in metrics.points:
            self.assertGreater(pt.throughput_items_per_sec, 0.0)
            self.assertGreaterEqual(pt.p95_batch_latency_ms, 0.0)
            self.assertEqual(pt.accumulator_effects, 5)

    def test_parity_report_serialization_contains_expected_keys(self) -> None:
        rows = generate_synthetic_stream(count=20, seed=101, include_faults=False)
        payload = self.bench.run_parity_suite(rows).to_dict()
        self.assertIn("all_passed", payload)
        self.assertIn("max_overall_delta", payload)
        self.assertIn("cases", payload)


if __name__ == "__main__":
    unittest.main()
