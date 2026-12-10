from __future__ import annotations

import random
import time
import tracemalloc
from dataclasses import replace
from typing import Mapping, Sequence

from ..calandria_merge.api import CalandriaMerger
from ..calandria_merge.types import MergedEffectState
from ..evap_version_db.types import RuleVersion
from ..fouling_grad_sched.api import FoulingGradScheduler
from ..invert_bias_gate.api import InvertBiasGate
from ..pan_stream_loader.api import PanStreamLoader
from ..pan_stream_loader.types import PanReading
from ..syrup_brix_norm.api import SyrupBrixNormalizer
from ..tube_governance.api import (
    TubeGovernance,
    adjudicate_suppression_profiles,
    default_suppression_profiles,
)
from ..tube_governance.types import AdjudicationRecord, PolicyEvaluation, SuppressionProfile
from .types import (
    BenchMetrics,
    GovernanceOverheadReport,
    GovernanceParityCase,
    GovernanceParityReport,
    MemoryScalingPoint,
    ParityCaseResult,
    ParitySuiteReport,
)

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


def generate_governance_calibration_stream(
    count: int = 150,
    seed: int = 4051,
    target_shard: str = "tube-b",
    invert_level: float = 2.9,
    htc_factor: float = 0.72,
    brix_factor: float = 0.985,
    base_ts: float = 1710000000.0,
) -> tuple[list[PanReading], list[PanReading]]:
    """Return (clean, anomalous) stream pair for suppression-profile adjudication.

    The anomalous copy injects a chronic sub-limit invert elevation (below the gate
    isolation threshold) plus degraded heat transfer on one tube shard, reproducing
    the persistent tube-bundle drift that distorts per-effect HTC and fouling estimates.
    """
    clean = generate_synthetic_stream(count=count, seed=seed, include_faults=False, base_ts=base_ts)
    rng = random.Random(seed + 77)
    anomalous: list[PanReading] = []
    for row in clean:
        if row.tube_shard_id == target_shard:
            anomalous.append(
                replace(
                    row,
                    brix_deg=round(row.brix_deg * brix_factor, 6),
                    htc_wm2k=round(row.htc_wm2k * htc_factor, 4),
                    invert_pct=round(invert_level + rng.uniform(-0.06, 0.06), 4),
                )
            )
        else:
            anomalous.append(row)
    return clean, anomalous


def _run_governed_pipeline(
    rows: Sequence[PanReading],
    rule: RuleVersion,
    profile: SuppressionProfile | None,
    watermark_ts: float,
    micro: int = 12,
) -> tuple[dict[str, MergedEffectState], dict[str, float], TubeGovernance | None]:
    """Run the full alignment pipeline with optional tube governance over micro-batches."""
    loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(rule), InvertBiasGate(rule)
    governance = TubeGovernance(rule, profile) if profile is not None else None
    merger, sched = CalandriaMerger(rule), FoulingGradScheduler(rule)
    chunks = loader.slice_micro_batches(list(rows), max(1, micro))
    for idx, chunk in enumerate(chunks):
        win = loader.ingest_batch(f"gov-chk-{idx}", chunk, watermark_ts=watermark_ts)
        gate_rep = gate.evaluate_window(win)
        gov_weights = None
        if governance is not None:
            isolated_ids = {a.reading_id for a in gate_rep.alerts}
            gov_weights = governance.observe_window(win, isolated_ids).weights_by_reading
        delta = merger.build_batch_delta(norm.normalize_window(win), gate_rep, gov_weights)
        merger.apply_delta(delta)
    states = merger.snapshot_merged_states()
    theta = sched.compute_aligned_theta(states).theta_by_effect
    return states, theta, governance


def _max_effect_attr_delta(
    ref_states: Mapping[str, MergedEffectState],
    cand_states: Mapping[str, MergedEffectState],
    attr: str,
) -> float:
    worst = 0.0
    for eff in sorted(set(ref_states) | set(cand_states)):
        ref, cand = ref_states.get(eff), cand_states.get(eff)
        if ref is None or cand is None:
            return float("inf")
        worst = max(worst, abs(getattr(ref, attr) - getattr(cand, attr)))
    return worst


def _max_theta_delta(ref_theta: Mapping[str, float], cand_theta: Mapping[str, float]) -> float:
    worst = 0.0
    for eff in sorted(set(ref_theta) | set(cand_theta)):
        if eff not in ref_theta or eff not in cand_theta:
            return float("inf")
        worst = max(worst, abs(ref_theta[eff] - cand_theta[eff]))
    return worst


def _max_alignment_delta(
    ref_states: Mapping[str, MergedEffectState], ref_theta: Mapping[str, float],
    cand_states: Mapping[str, MergedEffectState], cand_theta: Mapping[str, float],
) -> float:
    """Max deviation across brix/HTC mean+std, fouling gradient, and theta."""
    worst = 0.0
    for attr in ("brix_mean", "brix_std", "htc_mean", "htc_std", "weighted_fouling_grad"):
        worst = max(worst, _max_effect_attr_delta(ref_states, cand_states, attr))
    return max(worst, _max_theta_delta(ref_theta, cand_theta))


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

    def run_governance_parity_suite(
        self,
        profile: SuppressionProfile | None = None,
        tolerance: float = 1e-12,
    ) -> GovernanceParityReport:
        """Verify governed split-vs-whole alignment under degenerate stream conditions.

        Covers high baseline noise (large DC offset), washout (CIP) empty batches, and
        zero-variance constant streams. Governance must stay a no-op on healthy data:
        governed whole-batch output must match the ungoverned whole-batch exactly, and
        micro-batch splitting must match the governed whole batch within tolerance.
        """
        profiles_profile = profile
        if profiles_profile is None:
            profiles_profile = default_suppression_profiles()[1]

        base_noise = generate_synthetic_stream(count=48, seed=8101, include_faults=False, offset_shift=1e7)
        washout_rows: list[PanReading] = []
        for i, row in enumerate(generate_synthetic_stream(count=45, seed=8201, include_faults=False)):
            washout_rows.append(replace(row, is_washout=True) if (i // 3) in (2, 5) else row)
        zero_var_rows = [
            PanReading(
                reading_id=f"zv-{i:03d}",
                effect_id=EFFECT_IDS[i % len(EFFECT_IDS)],
                tube_shard_id=TUBE_SHARDS[i % len(TUBE_SHARDS)],
                event_ts=1710000000.0 + float(i) * 2.5,
                brix_deg=63.25,
                steam_kpa=172.5,
                htc_wm2k=2420.0,
                invert_pct=0.5,
            )
            for i in range(40)
        ]
        scenarios = (
            ("high_baseline_noise", base_noise),
            ("washout_empty_batches", washout_rows),
            ("zero_variance_constant", zero_var_rows),
        )

        cases: list[GovernanceParityCase] = []
        for name, rows in scenarios:
            wm = max(r.event_ts for r in rows)
            whole_states, whole_theta, _ = _run_governed_pipeline(rows, self._rule, profiles_profile, wm, micro=len(rows))
            split_states, split_theta, _ = _run_governed_pipeline(rows, self._rule, profiles_profile, wm, micro=7)
            plain_states, plain_theta, _ = _run_governed_pipeline(rows, self._rule, None, wm, micro=len(rows))
            split_delta = _max_alignment_delta(whole_states, whole_theta, split_states, split_theta)
            noop_delta = _max_alignment_delta(plain_states, plain_theta, whole_states, whole_theta)
            active_count = sum(st.count for st in whole_states.values())
            cases.append(
                GovernanceParityCase(
                    scenario=name,
                    passed=max(split_delta, noop_delta) <= tolerance,
                    max_split_delta=split_delta,
                    max_noop_delta=noop_delta,
                    active_count=active_count,
                )
            )
        return GovernanceParityReport(
            rule_version=self._rule.version_id,
            profile_name=profiles_profile.name,
            tolerance=tolerance,
            all_passed=all(c.passed for c in cases),
            cases=tuple(cases),
        )

    def run_governance_adjudication(
        self,
        count: int = 150,
        seed: int = 4051,
        estimate_tolerance_htc: float = 120.0,
        estimate_tolerance_theta: float = 0.008,
        warning_delay_budget: float = 6.0,
    ) -> AdjudicationRecord:
        """Evaluate candidate suppression profiles and adjudicate both acceptance criteria.

        Measures, per candidate, the maximum HTC/theta deviation from the clean-stream
        baseline and the acid-hydrolysis warning delay on the persistently anomalous
        tube shard, then selects the profile satisfying both criteria simultaneously.
        """
        clean_rows, anomalous_rows = generate_governance_calibration_stream(count=count, seed=seed)
        wm = max(r.event_ts for r in anomalous_rows)
        base_states, base_theta, _ = _run_governed_pipeline(clean_rows, self._rule, None, wm)
        ung_states, ung_theta, _ = _run_governed_pipeline(anomalous_rows, self._rule, None, wm)
        ungoverned_htc = _max_effect_attr_delta(base_states, ung_states, "htc_mean")
        ungoverned_theta = _max_theta_delta(base_theta, ung_theta)

        evaluations: list[PolicyEvaluation] = []
        for profile in default_suppression_profiles():
            states, theta, governance = _run_governed_pipeline(anomalous_rows, self._rule, profile, wm)
            assert governance is not None
            htc_dev = _max_effect_attr_delta(base_states, states, "htc_mean")
            theta_dev = _max_theta_delta(base_theta, theta)
            shard_states = governance.shard_states()
            anomalous_shards = {sid for sid, st in shard_states.items() if st.anomalous_seen > 0}
            warned_shards = {w.tube_shard_id for w in governance.warnings()}
            unwarned = len(anomalous_shards - warned_shards)
            delays = [w.delay_readings for w in governance.warnings()]
            max_delay = float("inf") if unwarned else (float(max(delays)) if delays else 0.0)
            estimate_ok = htc_dev <= estimate_tolerance_htc and theta_dev <= estimate_tolerance_theta
            warning_ok = unwarned == 0 and max_delay <= warning_delay_budget
            evaluations.append(
                PolicyEvaluation(
                    profile_name=profile.name,
                    max_htc_deviation=htc_dev,
                    max_theta_deviation=theta_dev,
                    max_warning_delay_readings=max_delay,
                    unwarned_shards=unwarned,
                    suppressed_shards=tuple(
                        sid for sid, st in sorted(shard_states.items()) if st.status == "SUPPRESSED"
                    ),
                    warned_shards=tuple(sorted(warned_shards)),
                    estimate_ok=estimate_ok,
                    warning_ok=warning_ok,
                )
            )
        return adjudicate_suppression_profiles(
            evaluations,
            rule_version=self._rule.version_id,
            estimate_tolerance_htc=estimate_tolerance_htc,
            estimate_tolerance_theta=estimate_tolerance_theta,
            warning_delay_budget=warning_delay_budget,
            ungoverned_max_htc_deviation=ungoverned_htc,
            ungoverned_max_theta_deviation=ungoverned_theta,
        )

    def _run_streaming_point(
        self,
        total_items: int,
        batch_size: int,
        use_governance: bool,
    ) -> MemoryScalingPoint:
        loader, norm, gate = PanStreamLoader(), SyrupBrixNormalizer(self._rule), InvertBiasGate(self._rule)
        governance = TubeGovernance(self._rule) if use_governance else None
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
            gate_rep = gate.evaluate_window(win)
            gov_weights = None
            if governance is not None:
                isolated_ids = {a.reading_id for a in gate_rep.alerts}
                gov_weights = governance.observe_window(win, isolated_ids).weights_by_reading
            states = merger.apply_delta(
                merger.build_batch_delta(norm.normalize_window(win), gate_rep, gov_weights)
            )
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
        return MemoryScalingPoint(
            total_items, batch_idx, elapsed_ms, tput, p95, peak_bytes / 1024.0,
            len(merger.snapshot_merged_states()),
        )

    def run_governance_overhead_bench(
        self,
        item_counts: Sequence[int] = (200, 600),
        batch_size: int = 25,
        p95_relax_factor: float = 3.0,
        p95_abs_slack_ms: float = 1.0,
        mem_relax_factor: float = 1.5,
        mem_abs_slack_kb: float = 256.0,
    ) -> GovernanceOverheadReport:
        """Compare governed vs ungoverned streaming latency and peak memory budgets."""
        baseline_points: list[MemoryScalingPoint] = []
        governed_points: list[MemoryScalingPoint] = []
        max_p95_ratio = 0.0
        max_mem_ratio = 0.0
        latency_ok = True
        memory_ok = True
        for total_items in item_counts:
            base_pt = self._run_streaming_point(total_items, batch_size, use_governance=False)
            gov_pt = self._run_streaming_point(total_items, batch_size, use_governance=True)
            baseline_points.append(base_pt)
            governed_points.append(gov_pt)
            p95_ratio = gov_pt.p95_batch_latency_ms / max(base_pt.p95_batch_latency_ms, 1e-6)
            mem_ratio = gov_pt.peak_mem_kb / max(base_pt.peak_mem_kb, 1e-6)
            max_p95_ratio = max(max_p95_ratio, p95_ratio)
            max_mem_ratio = max(max_mem_ratio, mem_ratio)
            if gov_pt.p95_batch_latency_ms > base_pt.p95_batch_latency_ms * p95_relax_factor + p95_abs_slack_ms:
                latency_ok = False
            if gov_pt.peak_mem_kb > base_pt.peak_mem_kb * mem_relax_factor + mem_abs_slack_kb:
                memory_ok = False
        return GovernanceOverheadReport(
            rule_version=self._rule.version_id,
            batch_size=batch_size,
            baseline_points=tuple(baseline_points),
            governed_points=tuple(governed_points),
            max_p95_ratio=max_p95_ratio,
            max_mem_ratio=max_mem_ratio,
            latency_within_budget=latency_ok,
            memory_within_budget=memory_ok,
        )
