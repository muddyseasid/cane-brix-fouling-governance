from __future__ import annotations

import math
import unittest

from cane_brix_accum.pan_stream_loader import (
    PanReading,
    PanStreamLoader,
    StreamLoadError,
    coerce_reading,
)


def _sample(rid: str, eff: str = "E1", shard: str = "tube-a", ts: float = 100.0, **kwargs) -> PanReading:
    defaults = dict(
        brix_deg=65.2,
        steam_kpa=180.0,
        htc_wm2k=2410.0,
        invert_pct=0.5,
        is_washout=False,
        is_padding=False,
    )
    defaults.update(kwargs)
    return PanReading(reading_id=rid, effect_id=eff, tube_shard_id=shard, event_ts=ts, **defaults)


class TestPanStreamLoader(unittest.TestCase):
    def test_causal_watermark_fences_future_records(self) -> None:
        loader = PanStreamLoader()
        rows = [
            _sample("r1", ts=100.0),
            _sample("r2", ts=105.0),
            _sample("r3-future", ts=115.0),
        ]
        win = loader.ingest_batch("b-wm", rows, watermark_ts=105.0)
        self.assertEqual(win.report.active_count, 2)
        self.assertEqual(win.report.future_fenced, 1)
        self.assertEqual(win.report.future_fenced_ids, ("r3-future",))
        self.assertEqual([r.reading_id for r in win.active_readings], ["r1", "r2"])

    def test_washout_and_padding_masks_zero_weight(self) -> None:
        loader = PanStreamLoader()
        rows = [
            _sample("r-ok", ts=100.0),
            _sample("r-wash", ts=101.0, is_washout=True),
            _sample("r-pad", ts=102.0, is_padding=True),
        ]
        win = loader.ingest_batch("b-mask", rows, watermark_ts=120.0)
        self.assertEqual(win.report.active_count, 1)
        self.assertEqual(win.report.washout_masked, 1)
        self.assertEqual(win.report.padding_masked, 1)
        inactive = [m for m in win.masked_readings if not m.is_active]
        self.assertTrue(all(m.weight_mask == 0.0 for m in inactive))

    def test_sentinel_and_nonfinite_values_masked(self) -> None:
        loader = PanStreamLoader()
        rows = [
            _sample("r-valid", ts=100.0),
            _sample("r-sent", ts=101.0, brix_deg=-999.0),
            _sample("r-nan", ts=102.0, htc_wm2k=math.nan),
            _sample("r-inf", ts=103.0, steam_kpa=math.inf),
        ]
        win = loader.ingest_batch("b-sent", rows, watermark_ts=120.0)
        self.assertEqual(win.report.active_count, 1)
        self.assertEqual(win.report.sentinel_masked, 3)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        loader = PanStreamLoader()
        rows_a = [_sample("r3", "E2", "tube-b", 103.0), _sample("r1", "E1", "tube-a", 101.0), _sample("r2", "E1", "tube-b", 102.0)]
        rows_b = list(reversed(rows_a))
        win_a = loader.ingest_batch("b-a", rows_a, watermark_ts=200.0)
        win_b = loader.ingest_batch("b-b", rows_b, watermark_ts=200.0)
        self.assertEqual(
            [r.reading_id for r in win_a.active_readings],
            [r.reading_id for r in win_b.active_readings],
        )

    def test_slice_micro_batches_with_padding(self) -> None:
        loader = PanStreamLoader()
        rows = [_sample(f"r{i}", ts=100.0 + i) for i in range(5)]
        chunks = loader.slice_micro_batches(rows, micro_batch_size=3, pad_to_multiple=True)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[1]), 3)
        self.assertTrue(chunks[1][2].is_padding)

    def test_partition_by_tube_shard_preserves_all_records(self) -> None:
        loader = PanStreamLoader()
        rows = [
            _sample("r1", shard="tube-b"),
            _sample("r2", shard="tube-a"),
            _sample("r3", shard="tube-b"),
        ]
        shards = loader.partition_by_tube_shard(rows)
        self.assertEqual(list(shards.keys()), ["tube-a", "tube-b"])
        self.assertEqual(len(shards["tube-b"]), 2)

    def test_coerce_reading_rejects_missing_fields(self) -> None:
        with self.assertRaises(StreamLoadError):
            coerce_reading({"reading_id": "bad", "effect_id": "E1"})
        with self.assertRaises(StreamLoadError):
            PanStreamLoader().slice_micro_batches([], micro_batch_size=0)


if __name__ == "__main__":
    unittest.main()
