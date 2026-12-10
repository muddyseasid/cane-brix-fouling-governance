from __future__ import annotations

import math
import unittest

from cane_brix_accum.evap_version_db import RuleVersion
from cane_brix_accum.pan_stream_loader import PanReading, PanStreamLoader
from cane_brix_accum.syrup_brix_norm import SyrupBrixNormalizer, quantize_shifted


def _make_reading(rid: str, eff: str, brix: float, htc: float, **kwargs) -> PanReading:
    return PanReading(
        reading_id=rid,
        effect_id=eff,
        tube_shard_id="tube-a",
        event_ts=1000.0,
        brix_deg=brix,
        steam_kpa=180.0,
        htc_wm2k=htc,
        invert_pct=0.5,
        **kwargs,
    )


class TestSyrupBrixNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="norm-r1", brix_anchor=65.0, htc_anchor=2400.0, std_floor=1e-6)
        self.loader = PanStreamLoader()
        self.norm = SyrupBrixNormalizer(self.rule)

    def test_large_offset_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e8
        rows = [
            _make_reading("r1", "E1", offset + 1.0, offset + 10.0),
            _make_reading("r2", "E1", offset + 2.0, offset + 20.0),
            _make_reading("r3", "E1", offset + 3.0, offset + 30.0),
        ]
        win = self.loader.ingest_batch("b-off", rows)
        res = self.norm.normalize_window(win)
        mom = res.moments_by_effect["E1"]
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(mom.brix_mean, offset + 2.0, places=6)
        self.assertAlmostEqual(mom.brix_std, expected_std, places=6)
        self.assertFalse(mom.zero_var_guarded)

    def test_zero_variance_constant_stream_is_guarded(self) -> None:
        rows = [_make_reading(f"r{i}", "E2", 68.5, 2200.0) for i in range(4)]
        win = self.loader.ingest_batch("b-const", rows)
        res = self.norm.normalize_window(win)
        mom = res.moments_by_effect["E2"]
        self.assertTrue(mom.zero_var_guarded)
        self.assertEqual(mom.brix_std, self.rule.std_floor)
        self.assertTrue(all(math.isfinite(s.brix_z) and s.brix_z == 0.0 for s in res.samples))

    def test_empty_effect_bucket_returns_safe_anchor_defaults(self) -> None:
        rows = [_make_reading("r-wash", "E3", 70.0, 2100.0, is_washout=True)]
        win = self.loader.ingest_batch("b-empty", rows)
        res = self.norm.normalize_window(win, known_effects=("E3", "E4"))
        self.assertTrue(res.moments_by_effect["E3"].is_empty)
        self.assertTrue(res.moments_by_effect["E4"].is_empty)
        self.assertEqual(res.moments_by_effect["E4"].brix_mean, self.rule.brix_anchor)
        self.assertEqual(res.moments_by_effect["E4"].brix_std, 1.0)

    def test_masked_and_padded_rows_have_zero_contribution(self) -> None:
        active = [_make_reading("r1", "E1", 64.0, 2300.0), _make_reading("r2", "E1", 66.0, 2500.0)]
        padded = active + [
            _make_reading("p1", "E1", 9999.0, 99999.0, is_padding=True),
            _make_reading("w1", "E1", 120.0, 100.0, is_washout=True),
        ]
        r_clean = self.norm.normalize_window(self.loader.ingest_batch("c", active))
        r_pad = self.norm.normalize_window(self.loader.ingest_batch("p", padded))
        self.assertEqual(r_clean.moments_by_effect["E1"].sum_brix_q, r_pad.moments_by_effect["E1"].sum_brix_q)
        self.assertEqual(r_clean.moments_by_effect["E1"].sum_brix_sq_q, r_pad.moments_by_effect["E1"].sum_brix_sq_q)

    def test_order_invariance_of_quantized_moments(self) -> None:
        rows = [
            _make_reading("r1", "E1", 64.123456, 2310.5),
            _make_reading("r2", "E1", 65.987654, 2490.25),
            _make_reading("r3", "E1", 67.555555, 2220.75),
        ]
        m1 = self.norm.normalize_window(self.loader.ingest_batch("o1", rows)).moments_by_effect["E1"]
        m2 = self.norm.normalize_window(self.loader.ingest_batch("o2", list(reversed(rows)))).moments_by_effect["E1"]
        self.assertEqual(m1.sum_brix_q, m2.sum_brix_q)
        self.assertEqual(m1.sum_brix_sq_q, m2.sum_brix_sq_q)
        self.assertEqual(m1.brix_std, m2.brix_std)

    def test_rule_update_changes_anchor_and_shifted_integers(self) -> None:
        q1 = quantize_shifted(66.0, 65.0)
        q2 = quantize_shifted(66.0, 66.0)
        self.assertEqual(q1, 10**9)
        self.assertEqual(q2, 0)
        r2 = RuleVersion(version_id="norm-r2", brix_anchor=66.0, htc_anchor=2400.0)
        self.norm.update_rule(r2)
        res = self.norm.normalize_window(self.loader.ingest_batch("u", [_make_reading("r1", "E1", 66.0, 2400.0)]))
        self.assertEqual(res.rule_version, "norm-r2")
        self.assertEqual(res.samples[0].brix_shifted_q, 0)

    def test_single_sample_bucket_guards_std_cleanly(self) -> None:
        res = self.norm.normalize_window(self.loader.ingest_batch("s1", [_make_reading("r1", "E5", 71.2, 1850.0)]))
        mom = res.moments_by_effect["E5"]
        self.assertEqual(mom.count, 1)
        self.assertTrue(mom.zero_var_guarded)
        self.assertTrue(math.isfinite(res.samples[0].brix_z))


if __name__ == "__main__":
    unittest.main()
