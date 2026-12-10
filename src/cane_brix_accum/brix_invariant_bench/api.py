from __future__ import annotations

import random
import time
import tracemalloc
from typing import Mapping, Sequence

from ..calandria_merge.api import CalandriaMerger
from ..calandria_merge.types import MergedEffectState
from ..evap_version_db.types import RuleVersion
from ..fouling_grad_sched.api import FoulingGradScheduler
from ..invert_bias_gate.api import InvertBiasGate
from ..pan_stream_loader.api import PanStreamLoader
from ..pan_stream_loader.types import PanReading
from ..syrup_brix_norm.api import SyrupBrixNormalizer
from .types import BenchMetrics, MemoryScalingPoint, ParityCaseResult, ParitySuiteReport

EFFECT_IDS = ("E1", "E2", "E3", "E4", "E5")
TUBE_SHARDS = ("tube-a", "tube-b", "tube-c", "tube-d")


def generate_synthetic_stream(
    count: int = 80, seed: int = 9904, include_faults: bool = True,
    offset_shift: float = 0.0, base_ts: float = 1710000000.0,
) -> list[PanReading]:
    """Generate deterministic multi-effect cane evaporator telemetry with realistic disturbances."""
    rng = random.Random(seed)
    readings: list[PanReading] = []
    for idx in range(count):
        eff_idx = idx % len(EFFECT_IDS)
        brix = 16.0 + eff_idx * 12.2 + rng.uniform(-0.85, 0.95) + offset_shift
        htc = 2850.0 - eff_idx * 340.0 + rng.uniform(-65.0, 65.0) + offset_shift
        steam = 210.0 - eff_idx * 32.0 + rng.uniform(-4.0, 4.0)
        invert = 0.35 + eff_idx * 0.14 + rng.uniform(0.0, 0.25)
        is_washout = False
        if include_faults:
            if idx % 23 == 7:
                is_washout = True
            elif idx % 29 == 11:
                invert = 4.8 + rng.uniform(0.1, 1.2)
            elif idx % 31 == 19:
                brix = -999.0
        readings.append(
            PanReading(
                f"r-{idx:05d}", EFFECT_IDS[eff_idx],
                TUBE_SHARDS[(idx // len(EFFECT_IDS) + idx) % len(TUBE_SHARDS)],
                base_ts + float(idx) * 2.5,
                round(brix, 6), round(steam, 4), round(htc, 4), round(invert, 4), is_washout, False,
            )
        )
    return readings


def _compare_states(
    strategy: str,
    ref_states: Mapping[str, MergedEffectState], ref_theta: Mapping[str, float],
    cand_states: Mapping[str, MergedEffectState], cand_theta: Mapping[str, float],
    tolerance: float,
) -> ParityCaseResult:
    max_bx_m = max_bx_s = max_grad = max_theta = 0.0
    active_count = 0
    for eff in sorted(set(ref_states) | set(cand_states)):
        r, c = ref_states.get(eff), cand_states.get(eff)
        if r is None or c is None:
            return ParityCaseResult(strategy, False, float("inf"), float("inf"), float("inf"), float("inf"), 0)
        active_count += c.count
        max_bx_m = max(max_bx_m, abs(r.brix_mean - c.brix_mean))
        max_bx_s = max(max_bx_s, abs(r.brix_std - c.brix_std))
        max_grad = max(max_grad, abs(r.weighted_fouling_grad - c.weighted_fouling_grad))
        max_theta = max(max_theta, abs(ref_theta.get(eff, 0.0) - cand_theta.get(eff, 0.0)))
    passed = max(max_bx_m, max_bx_s, max_grad, max_theta) <= tolerance
    return ParityCaseResult(strategy, passed, max_bx_m, max_bx_s, max_grad, max_theta, active_count)


class BrixInvariantBench:
    """Verifies cross-partition numeric parity and bounded O(N) streaming memory."""

    def __init__(self, rule: RuleVersion) -> None:
        self._rule = rule

    def _run_chunks(self, chunks: Sequence[Sequence[PanReading]], watermark_ts: float) -> tuple[dict[str, MergedEffectState], dict[str, float]]:
        loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(self._rule), InvertBiasGate(self._rule)
        merger, sched = CalandriaMerger(self._rule), FoulingGradScheduler(self._rule)
        for idx, chunk in enumerate(chunks):
            win = loader.ingest_batch(f"chk-{idx}", chunk, watermark_ts=watermark_ts)
            merger.apply_delta(merger.build_batch_delta(norm.normalize_window(win), gate.evaluate_window(win)))
        states = merger.snapshot_merged_states()
        return states, sched.compute_aligned_theta(states).theta_by_effect

    def _run_sharded(self, readings: Sequence[PanReading], watermark_ts: float) -> tuple[dict[str, MergedEffectState], dict[str, float]]:
        loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(self._rule), InvertBiasGate(self._rule)
        merger, sched = CalandriaMerger(self._rule), FoulingGradScheduler(self._rule)
        accs = []
        for sid, srows in loader.partition_by_tube_shard(readings).items():
            win = loader.ingest_batch(f"shard-{sid}", srows, watermark_ts=watermark_ts)
            accs.append(merger.build_shard_accumulator(sid, norm.normalize_window(win), gate.evaluate_window(win)))
        states = merger.apply_delta(merger.merge_shards(list(reversed(accs))))
        return states, sched.compute_aligned_theta(states).theta_by_effect

    def _run_retraction_roundtrip(self, readings: Sequence[PanReading], watermark_ts: float) -> tuple[dict[str, MergedEffectState], dict[str, float]]:
        loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(self._rule), InvertBiasGate(self._rule)
        merger, sched = CalandriaMerger(self._rule), FoulingGradScheduler(self._rule)
        w_main = loader.ingest_batch("main", readings, watermark_ts=watermark_ts)
        merger.apply_delta(merger.build_batch_delta(norm.normalize_window(w_main), gate.evaluate_window(w_main)))
        extra_rows = generate_synthetic_stream(count=10, seed=777, include_faults=False, base_ts=watermark_ts - 50.0)
        w_extra = loader.ingest_batch("late-faulty", extra_rows, watermark_ts=watermark_ts)
        extra_delta = merger.build_batch_delta(norm.normalize_window(w_extra), gate.evaluate_window(w_extra))
        merger.apply_delta(extra_delta)
        states = merger.retract_delta(extra_delta)
        return states, sched.compute_aligned_theta(states).theta_by_effect

    def run_parity_suite(self, readings: Sequence[PanReading], watermark_ts: float | None = None, tolerance: float = 1e-12) -> ParitySuiteReport:
        loader = PanStreamLoader()
        wm = watermark_ts if watermark_ts is not None else max((r.event_ts for r in readings), default=0.0)
        ref_states, ref_theta = self._run_chunks([readings], watermark_ts=wm)
        shuffled = list(readings)
        random.Random(42).shuffle(shuffled)
        strategies = [
            ("single_record", self._run_chunks(loader.slice_micro_batches(readings, 1), wm)),
            ("micro_batch_3", self._run_chunks(loader.slice_micro_batches(readings, 3), wm)),
            ("micro_batch_7_padded", self._run_chunks(loader.slice_micro_batches(readings, 7, pad_to_multiple=True), wm)),
            ("shuffled_order", self._run_chunks([shuffled], wm)),
            ("sharded_tree_reduce", self._run_sharded(readings, wm)),
            ("retraction_roundtrip", self._run_retraction_roundtrip(readings, wm)),
        ]
        cases = tuple(_compare_states(name, ref_states, ref_theta, cs, ct, tolerance) for name, (cs, ct) in strategies)
        return ParitySuiteReport(
            self._rule.version_id, tolerance, all(c.passed for c in cases),
            max((c.max_overall_delta for c in cases), default=0.0), cases,
        )

    def run_streaming_bench(self, item_counts: Sequence[int] = (200, 600), batch_size: int = 25) -> BenchMetrics:
        points: list[MemoryScalingPoint] = []
        for total_items in item_counts:
            loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(self._rule), InvertBiasGate(self._rule)
            merger, sched = CalandriaMerger(self._rule), FoulingGradScheduler(self._rule)
            latencies_ms: list[float] = []
            tracemalloc.start()
            t0 = time.perf_counter()
            produced = batch_idx = 0
            while produced < total_items:
                cur_n = min(batch_size, total_items - produced)
                chunk = generate_synthetic_stream(cur_n, 9904 + batch_idx, True, 0.0, 1710000000.0 + produced * 2.0)
                tb0 = time.perf_counter()
                win = loader.ingest_batch(f"b-{batch_idx}", chunk)
                states = merger.apply_delta(merger.build_batch_delta(norm.normalize_window(win), gate.evaluate_window(win)))
                sched.compute_aligned_theta(states)
                latencies_ms.append((time.perf_counter() - tb0) * 1000.0)
                produced += cur_n
                batch_idx += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            latencies_ms.sort()
            p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))] if latencies_ms else 0.0
            tput = (total_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            points.append(MemoryScalingPoint(total_items, batch_idx, elapsed_ms, tput, p95, peak_bytes / 1024.0, len(merger.snapshot_merged_states())))

        if len(points) >= 2 and points[0].peak_mem_kb > 0:
            item_ratio = max(1.0, points[-1].item_count / max(1, points[0].item_count))
            mem_ratio = points[-1].peak_mem_kb / points[0].peak_mem_kb
            linear_bounded = mem_ratio <= item_ratio * 1.5
        else:
            mem_ratio, linear_bounded = 1.0, True
        return BenchMetrics(self._rule.version_id, batch_size, tuple(points), mem_ratio, linear_bounded)
