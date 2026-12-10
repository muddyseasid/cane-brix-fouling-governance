from __future__ import annotations

import random
import unittest

from cane_brix_accum.calandria_merge import (
    CalandriaMergeError,
    CalandriaMerger,
    merge_scaled_tuples,
)
from cane_brix_accum.evap_version_db import RuleVersion
from cane_brix_accum.invert_bias_gate import InvertBiasGate
from cane_brix_accum.pan_stream_loader import PanReading, PanStreamLoader
from cane_brix_accum.syrup_brix_norm import SyrupBrixNormalizer


def _stream(n: int = 24) -> list[PanReading]:
    effects = ("E1", "E2", "E3")
    shards = ("tube-a", "tube-b", "tube-c")
    out: list[PanReading] = []
    for i in range(n):
        out.append(
            PanReading(
                reading_id=f"c-{i:03d}",
                effect_id=effects[i % 3],
                tube_shard_id=shards[(i // 3 + i) % 3],
                event_ts=1000.0 + i,
                brix_deg=64.0 + (i % 7) * 0.45 + 0.013 * i,
                steam_kpa=165.0 + (i % 5) * 4.0,
                htc_wm2k=2350.0 - (i % 6) * 28.5,
                invert_pct=0.4 + (i % 4) * 0.18,
            )
        )
    return out


class TestCalandriaMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="merge-r1")
        self.loader = PanStreamLoader()
        self.norm = SyrupBrixNormalizer(self.rule)
        self.gate = InvertBiasGate(self.rule)

    def _run_chunks(self, chunks: list[list[PanReading]]) -> CalandriaMerger:
        merger = CalandriaMerger(self.rule)
        for idx, chunk in enumerate(chunks):
            win = self.loader.ingest_batch(f"c-{idx}", chunk, watermark_ts=9999.0)
            delta = merger.build_batch_delta(self.norm.normalize_window(win), self.gate.evaluate_window(win))
            merger.apply_delta(delta)
        return merger

    def test_single_micro_full_exact_parity(self) -> None:
        rows = _stream(24)
        m_full = self._run_chunks([rows])
        m_micro = self._run_chunks(self.loader.slice_micro_batches(rows, 5))
        m_single = self._run_chunks(self.loader.slice_micro_batches(rows, 1))

        s_full = m_full.snapshot_merged_states()
        s_micro = m_micro.snapshot_merged_states()
        s_single = m_single.snapshot_merged_states()
        for eff in ("E1", "E2", "E3"):
            self.assertEqual(s_full[eff].exact_tuple, s_micro[eff].exact_tuple)
            self.assertEqual(s_full[eff].exact_tuple, s_single[eff].exact_tuple)
            self.assertEqual(s_full[eff].weighted_fouling_grad, s_single[eff].weighted_fouling_grad)

    def test_shuffled_order_exact_parity(self) -> None:
        rows = _stream(24)
        shuffled = list(rows)
        random.Random(123).shuffle(shuffled)
        s_ref = self._run_chunks([rows]).snapshot_merged_states()
        s_shuf = self._run_chunks([shuffled]).snapshot_merged_states()
        for eff in ("E1", "E2", "E3"):
            self.assertEqual(s_ref[eff].exact_tuple, s_shuf[eff].exact_tuple)

    def test_sharded_tree_reduction_matches_full_batch(self) -> None:
        rows = _stream(24)
        ref = self._run_chunks([rows]).snapshot_merged_states()

        merger = CalandriaMerger(self.rule)
        shards = self.loader.partition_by_tube_shard(rows)
        accs = []
        for sid, srows in shards.items():
            w = self.loader.ingest_batch(f"sh-{sid}", srows, watermark_ts=9999.0)
            accs.append(merger.build_shard_accumulator(sid, self.norm.normalize_window(w), self.gate.evaluate_window(w)))
        combined = merger.merge_shards(list(reversed(accs)))
        sharded_states = merger.apply_delta(combined)
        for eff in ("E1", "E2", "E3"):
            self.assertEqual(ref[eff].exact_tuple, sharded_states[eff].exact_tuple)

    def test_late_batch_retraction_restores_bit_exact_state(self) -> None:
        rows = _stream(24)
        m = CalandriaMerger(self.rule)
        w1 = self.loader.ingest_batch("b1", rows[:15], watermark_ts=9999.0)
        d1 = m.build_batch_delta(self.norm.normalize_window(w1), self.gate.evaluate_window(w1))
        before = m.apply_delta(d1)

        w2 = self.loader.ingest_batch("b2-late", rows[15:], watermark_ts=9999.0)
        d2 = m.build_batch_delta(self.norm.normalize_window(w2), self.gate.evaluate_window(w2))
        m.apply_delta(d2)
        after_retract = m.retract_delta(d2)

        for eff in before:
            self.assertEqual(before[eff].exact_tuple, after_retract[eff].exact_tuple)
            self.assertEqual(before[eff].weighted_fouling_grad, after_retract[eff].weighted_fouling_grad)

    def test_version_mismatch_raises_calandria_merge_error(self) -> None:
        rows = _stream(6)
        m1 = CalandriaMerger(self.rule)
        w = self.loader.ingest_batch("b", rows, watermark_ts=9999.0)
        d1 = m1.build_batch_delta(self.norm.normalize_window(w), self.gate.evaluate_window(w))

        rule2 = RuleVersion(version_id="merge-r2")
        m2 = CalandriaMerger(rule2)
        n2 = SyrupBrixNormalizer(rule2)
        g2 = InvertBiasGate(rule2)
        d2 = m2.build_batch_delta(n2.normalize_window(w), g2.evaluate_window(w))

        with self.assertRaises(CalandriaMergeError):
            merge_scaled_tuples(d1["E1"], d2["E1"])

    def test_retraction_underflow_is_rejected(self) -> None:
        rows = _stream(6)
        m = CalandriaMerger(self.rule)
        w = self.loader.ingest_batch("b", rows, watermark_ts=9999.0)
        d = m.build_batch_delta(self.norm.normalize_window(w), self.gate.evaluate_window(w))
        with self.assertRaises(CalandriaMergeError):
            m.retract_delta(d)

    def test_snapshot_roundtrip_and_global_gradient(self) -> None:
        rows = _stream(18)
        m1 = self._run_chunks([rows])
        raw = m1.export_raw_tuples()
        m2 = CalandriaMerger(self.rule)
        m2.restore_from_snapshot(self.rule, raw)
        self.assertEqual(m1.global_weighted_gradient(), m2.global_weighted_gradient())


if __name__ == "__main__":
    unittest.main()
