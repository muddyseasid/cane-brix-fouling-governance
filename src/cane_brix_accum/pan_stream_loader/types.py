from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class StreamLoadError(ValueError):
    """Raised when an evaporator sensor record violates structural schema rules."""


@dataclass(frozen=True)
class PanReading:
    """Single multi-effect sugar evaporator calandria telemetry reading."""

    reading_id: str
    effect_id: str
    tube_shard_id: str
    event_ts: float
    brix_deg: float
    steam_kpa: float
    htc_wm2k: float
    invert_pct: float = 0.45
    is_washout: bool = False
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, float, str]:
        return (self.effect_id, self.tube_shard_id, self.event_ts, self.reading_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reading_id": self.reading_id,
            "effect_id": self.effect_id,
            "tube_shard_id": self.tube_shard_id,
            "event_ts": self.event_ts,
            "brix_deg": self.brix_deg,
            "steam_kpa": self.steam_kpa,
            "htc_wm2k": self.htc_wm2k,
            "invert_pct": self.invert_pct,
            "is_washout": self.is_washout,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class MaskedReading:
    """Telemetry reading paired with active mask flag and exclusion reason."""

    reading: PanReading
    is_active: bool
    mask_reason: str = ""
    weight_mask: float = 1.0


@dataclass(frozen=True)
class MaskReport:
    """Summary of causal watermark fencing and inactive-slot masking."""

    total_received: int
    active_count: int
    washout_masked: int
    padding_masked: int
    sentinel_masked: int
    future_fenced: int
    future_fenced_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_masked(self) -> int:
        return self.washout_masked + self.padding_masked + self.sentinel_masked + self.future_fenced


@dataclass(frozen=True)
class BatchWindow:
    """Validated, causally fenced evaporator sampling batch ready for alignment."""

    batch_key: str
    watermark_ts: float
    masked_readings: tuple[MaskedReading, ...]
    report: MaskReport

    @property
    def active_readings(self) -> tuple[PanReading, ...]:
        return tuple(item.reading for item in self.masked_readings if item.is_active)

    def active_by_effect(self) -> dict[str, list[PanReading]]:
        grouped: dict[str, list[PanReading]] = {}
        for item in self.masked_readings:
            if item.is_active:
                grouped.setdefault(item.reading.effect_id, []).append(item.reading)
        return grouped
