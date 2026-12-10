from __future__ import annotations

import math
import unittest

from cane_brix_accum.evap_version_db import RuleVersion
from cane_brix_accum.invert_bias_gate import InvertBiasGate, stable_exp_weights
from cane_brix_accum.pan_stream_loader import PanReading, PanStreamLoader


def _reading(rid: str, eff: str, invert: float, steam: float = 160.0, **kwargs) -> PanReading:
    return PanReading(
        reading_id=rid,
        effect_id=eff,
        tube_shard_id="tube-a",
        event_ts=500.0,
        brix_deg=65.5,
        steam_kpa=steam,
        htc_wm2k=2350.0,
        invert_pct=invert,
        **kwargs,
    )


class TestInvertBiasGate(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = RuleVersion(version_id="gate-r1", invert_spike_limit=3.0)
        self.gate = InvertBiasGate(self.rule)
        self.loader = PanStreamLoader()

    def test_stable_exp_weights_survives_extreme_positive_and_negative_logits(self) -> None:
        w_pos = stable_exp_weights({"E1": 1200.0, "E2": 1199.0, "E3": 1195.0})
        self.assertAlmostEqual(math.fsum(w_pos.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in w_pos.values()))
        self.assertGreater(w_pos["E1"], w_pos["E2"])

        w_neg = stable_exp_weights({"E1": -1200.0, "E2": -1201.0, "E3": -2500.0})
        self.assertAlmostEqual(math.fsum(w_neg.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in w_neg.values()))
        self.assertEqual(w_neg["E3"], 0.0)

    def test_invert_spike_is_isolated_with_zero_weight_and_alert(self) -> None:
        rows = [
            _reading("r-normal", "E1", 0.6),
            _reading("r-spike", "E2", 5.2),
        ]
        win = self.loader.ingest_batch("b-spike", rows)
        rep = self.gate.evaluate_window(win)
        self.assertEqual(rep.isolated_count, 1)
        self.assertEqual(rep.active_passed_count, 1)
        self.assertEqual(rep.weight_for("r-spike"), 0.0)
        self.assertGreater(rep.weight_for("r-normal"), 0.25)
        self.assertEqual(len(rep.alerts), 1)
        self.assertEqual(rep.alerts[0].severity, "CRITICAL")

    def test_rule_threshold_switch_changes_isolation_boundary(self) -> None:
        row = _reading("r-mid", "E1", 2.4)
        _, w_r1, iso_r1 = self.gate.score_reading(row)
        self.assertFalse(iso_r1)
        self.assertGreater(w_r1, 0.0)

        tight = RuleVersion(version_id="gate-r2", invert_spike_limit=2.0)
        self.gate.update_rule(tight)
        _, w_r2, iso_r2 = self.gate.score_reading(row)
        self.assertTrue(iso_r2)
        self.assertEqual(w_r2, 0.0)

    def test_inactive_masked_rows_produce_no_alerts_and_zero_weight(self) -> None:
        rows = [_reading("r-wash-spike", "E3", 9.9, is_washout=True)]
        win = self.loader.ingest_batch("b-wash", rows)
        rep = self.gate.evaluate_window(win)
        self.assertEqual(rep.isolated_count, 0)
        self.assertEqual(len(rep.alerts), 0)
        self.assertEqual(rep.weight_for("r-wash-spike"), 0.0)

    def test_per_reading_reliability_is_batch_size_invariant(self) -> None:
        rows = [_reading("r1", "E1", 0.4), _reading("r2", "E2", 1.2), _reading("r3", "E3", 2.5)]
        rep_full = self.gate.evaluate_window(self.loader.ingest_batch("full", rows))
        for r in rows:
            rep_single = self.gate.evaluate_window(self.loader.ingest_batch(f"s-{r.reading_id}", [r]))
            self.assertEqual(rep_full.weight_for(r.reading_id), rep_single.weight_for(r.reading_id))

    def test_rank_effect_risks_is_deterministic_on_ties(self) -> None:
        ranked = self.gate.rank_effect_risks({"E3": 500.0, "E1": 500.0, "E2": 499.0})
        self.assertEqual([eff for eff, _ in ranked], ["E1", "E3", "E2"])
        self.assertAlmostEqual(ranked[0][1], ranked[1][1], places=12)

    def test_quarantine_summary_counts_per_effect(self) -> None:
        rows = [
            _reading("a1", "E2", 4.1),
            _reading("a2", "E2", 3.5),
            _reading("a3", "E4", 6.0),
        ]
        rep = self.gate.evaluate_window(self.loader.ingest_batch("q", rows))
        summary = self.gate.quarantine_summary(rep.alerts)
        self.assertEqual(summary, {"E2": 2, "E4": 1})


if __name__ == "__main__":
    unittest.main()
