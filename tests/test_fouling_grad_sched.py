from __future__ import annotations

import math
import unittest

from cane_brix_accum.calandria_merge import CalandriaMerger, ScaledMomentTuple
from cane_brix_accum.evap_version_db import RuleVersion
from cane_brix_accum.fouling_grad_sched import (
    FoulingGradScheduler,
    VersionIsolationError,
    clip_gradient_vector,
)
from cane_brix_accum.invert_bias_gate import InvertBiasGate
from cane_brix_accum.pan_stream_loader import PanReading, PanStreamLoader
from cane_brix_accum.syrup_brix_norm import SyrupBrixNormalizer


def _rows(n: int = 12) -> list[PanReading]:
    return [
        PanReading(
            reading_id=f"fg-{i}",
            effect_id="E1" if i % 2 == 0 else "E2",
            tube_shard_id="tube-a",
            event_ts=2000.0 + i,
            brix_deg=66.0 + (i % 5) * 0.7,
            steam_kpa=170.0,
            htc_wm2k=2250.0 - (i % 4) * 45.0,
            invert_pct=0.5,
        )
        for i in range(n)
    ]


class TestFoulingGradSched(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="sched-r1", fouling_lr=0.1, decay_factor=0.05, clip_norm=2.0)
        self.loader = PanStreamLoader()
        self.norm = SyrupBrixNormalizer(self.rule)
        self.gate = InvertBiasGate(self.rule)

    def test_clip_gradient_vector_enforces_l2_bound(self) -> None:
        clipped, rep = clip_gradient_vector({"E1": 3.0, "E2": 4.0}, clip_norm=2.5)
        self.assertTrue(rep.was_clipped)
        self.assertAlmostEqual(rep.raw_l2_norm, 5.0, places=12)
        norm_after = math.hypot(clipped["E1"], clipped["E2"])
        self.assertAlmostEqual(norm_after, 2.5, places=12)

    def test_micro_batch_accumulation_equals_full_batch_flush(self) -> None:
        rows = _rows(12)
        m_full = CalandriaMerger(self.rule)
        w_full = self.loader.ingest_batch("full", rows, watermark_ts=9999.0)
        d_full = m_full.build_batch_delta(self.norm.normalize_window(w_full), self.gate.evaluate_window(w_full))

        sched_full = FoulingGradScheduler(self.rule)
        sched_full.accumulate_micro_delta(d_full)
        res_full = sched_full.flush_accumulated_step()

        sched_micro = FoulingGradScheduler(self.rule)
        for idx, chunk in enumerate(self.loader.slice_micro_batches(rows, 3)):
            w = self.loader.ingest_batch(f"m-{idx}", chunk, watermark_ts=9999.0)
            d = m_full.build_batch_delta(self.norm.normalize_window(w), self.gate.evaluate_window(w))
            sched_micro.accumulate_micro_delta(d)
        res_micro = sched_micro.flush_accumulated_step()

        self.assertEqual(res_full.theta_by_effect, res_micro.theta_by_effect)
        self.assertEqual(res_full.raw_gradients, res_micro.raw_gradients)

    def test_version_switch_isolates_pending_micro_buffers(self) -> None:
        rows = _rows(6)
        merger = CalandriaMerger(self.rule)
        w = self.loader.ingest_batch("b1", rows, watermark_ts=9999.0)
        delta = merger.build_batch_delta(self.norm.normalize_window(w), self.gate.evaluate_window(w))

        sched = FoulingGradScheduler(self.rule)
        sched.accumulate_micro_delta(delta)
        self.assertEqual(sched.current_state().pending_micro_steps, 1)

        r2 = RuleVersion(version_id="sched-r2", fouling_lr=0.2, decay_factor=0.01, clip_norm=3.0)
        sched.switch_rule(r2)
        self.assertEqual(sched.current_state().pending_micro_steps, 0)
        self.assertEqual(sched.current_state().rule_version, "sched-r2")
        self.assertEqual(sched.current_state().theta_by_effect, {})

    def test_mismatched_version_delta_raises_version_isolation_error(self) -> None:
        sched = FoulingGradScheduler(self.rule)
        stale_tuple = ScaledMomentTuple(
            effect_id="E1",
            rule_version="stale-r0",
            brix_anchor=65.0,
            htc_anchor=2400.0,
            count=1,
            sum_weighted_grad_q=100,
            sum_weight_q=100,
        )
        with self.assertRaises(VersionIsolationError):
            sched.accumulate_micro_delta({"E1": stale_tuple})

    def test_mismatched_merged_state_raises_version_isolation_error(self) -> None:
        other = RuleVersion(version_id="other-r9")
        merger = CalandriaMerger(other)
        n2 = SyrupBrixNormalizer(other)
        g2 = InvertBiasGate(other)
        w = self.loader.ingest_batch("b", _rows(4), watermark_ts=9999.0)
        states = merger.apply_delta(merger.build_batch_delta(n2.normalize_window(w), g2.evaluate_window(w)))

        sched = FoulingGradScheduler(self.rule)
        with self.assertRaises(VersionIsolationError):
            sched.compute_aligned_theta(states)

    def test_decay_reduces_effective_learning_rate_monotonically(self) -> None:
        rows = _rows(6)
        merger = CalandriaMerger(self.rule)
        w = self.loader.ingest_batch("b", rows, watermark_ts=9999.0)
        delta = merger.build_batch_delta(self.norm.normalize_window(w), self.gate.evaluate_window(w))
        sched = FoulingGradScheduler(self.rule)
        sched.accumulate_micro_delta(delta)
        step1 = sched.flush_accumulated_step()
        sched.accumulate_micro_delta(delta)
        step2 = sched.flush_accumulated_step()
        self.assertGreater(step1.effective_lr, step2.effective_lr)

    def test_restore_version_theta_clears_stale_pending(self) -> None:
        sched = FoulingGradScheduler(self.rule)
        sched.restore_version_theta(self.rule, {"E1": 0.42, "E2": 0.31}, step_count=4)
        st = sched.current_state()
        self.assertEqual(st.theta_by_effect, {"E1": 0.42, "E2": 0.31})
        self.assertEqual(st.step_count, 4)
        self.assertEqual(st.pending_micro_steps, 0)


if __name__ == "__main__":
    unittest.main()
