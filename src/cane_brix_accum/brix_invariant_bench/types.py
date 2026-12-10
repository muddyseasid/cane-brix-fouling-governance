from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParityCaseResult:
    """Comparison metrics for one batch-partitioning strategy against full-batch baseline."""

    strategy: str
    passed: bool
    max_brix_mean_delta: float
    max_brix_std_delta: float
    max_grad_delta: float
    max_theta_delta: float
    active_count: int

    @property
    def max_overall_delta(self) -> float:
        return max(
            self.max_brix_mean_delta,
            self.max_brix_std_delta,
            self.max_grad_delta,
            self.max_theta_delta,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "passed": self.passed,
            "max_brix_mean_delta": self.max_brix_mean_delta,
            "max_brix_std_delta": self.max_brix_std_delta,
            "max_grad_delta": self.max_grad_delta,
            "max_theta_delta": self.max_theta_delta,
            "max_overall_delta": self.max_overall_delta,
            "active_count": self.active_count,
        }


@dataclass(frozen=True)
class ParitySuiteReport:
    """Aggregate report covering all batch-split, order, shard, and retraction invariants."""

    rule_version: str
    tolerance: float
    all_passed: bool
    max_overall_delta: float
    cases: tuple[ParityCaseResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "tolerance": self.tolerance,
            "all_passed": self.all_passed,
            "max_overall_delta": self.max_overall_delta,
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass(frozen=True)
class MemoryScalingPoint:
    """Single throughput and tracemalloc memory sample at a given stream size."""

    item_count: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_mem_kb: float
    accumulator_effects: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 1),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_mem_kb": round(self.peak_mem_kb, 2),
            "accumulator_effects": self.accumulator_effects,
        }


@dataclass(frozen=True)
class BenchMetrics:
    """End-to-end streaming benchmark output verifying O(N) memory stability."""

    rule_version: str
    batch_size: int
    points: tuple[MemoryScalingPoint, ...]
    mem_growth_ratio: float
    linear_bounded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "batch_size": self.batch_size,
            "points": [p.to_dict() for p in self.points],
            "mem_growth_ratio": round(self.mem_growth_ratio, 3),
            "linear_bounded": self.linear_bounded,
        }


@dataclass(frozen=True)
class GovernanceParityCase:
    """Split-vs-whole alignment metrics for one degenerate-condition governance scenario."""

    scenario: str
    passed: bool
    max_split_delta: float
    max_noop_delta: float
    active_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "passed": self.passed,
            "max_split_delta": self.max_split_delta,
            "max_noop_delta": self.max_noop_delta,
            "active_count": self.active_count,
        }


@dataclass(frozen=True)
class GovernanceParityReport:
    """Aggregate governance alignment report across degenerate stream conditions."""

    rule_version: str
    profile_name: str
    tolerance: float
    all_passed: bool
    cases: tuple[GovernanceParityCase, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "profile_name": self.profile_name,
            "tolerance": self.tolerance,
            "all_passed": self.all_passed,
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass(frozen=True)
class GovernanceOverheadReport:
    """Latency and peak-memory comparison of governed vs ungoverned streaming evaluation."""

    rule_version: str
    batch_size: int
    baseline_points: tuple[MemoryScalingPoint, ...]
    governed_points: tuple[MemoryScalingPoint, ...]
    max_p95_ratio: float
    max_mem_ratio: float
    latency_within_budget: bool
    memory_within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "batch_size": self.batch_size,
            "baseline_points": [p.to_dict() for p in self.baseline_points],
            "governed_points": [p.to_dict() for p in self.governed_points],
            "max_p95_ratio": round(self.max_p95_ratio, 3),
            "max_mem_ratio": round(self.max_mem_ratio, 3),
            "latency_within_budget": self.latency_within_budget,
            "memory_within_budget": self.memory_within_budget,
        }
