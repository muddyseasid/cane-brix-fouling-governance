from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .types import BatchWindow, MaskedReading, MaskReport, PanReading, StreamLoadError

SENTINEL_FLOOR = -900.0


def _is_valid_numeric(value: float) -> bool:
    return math.isfinite(value) and value > SENTINEL_FLOOR


def coerce_reading(raw: PanReading | dict[str, Any]) -> PanReading:
    """Convert raw mapping or PanReading instance into a validated PanReading."""
    if isinstance(raw, PanReading):
        return raw
    if not isinstance(raw, dict):
        raise StreamLoadError(f"Unsupported reading payload type: {type(raw).__name__}")
    required = ("reading_id", "effect_id", "event_ts", "brix_deg", "steam_kpa", "htc_wm2k")
    for key in required:
        if key not in raw:
            raise StreamLoadError(f"Missing required telemetry field: {key}")
    try:
        return PanReading(
            reading_id=str(raw["reading_id"]),
            effect_id=str(raw["effect_id"]),
            tube_shard_id=str(raw.get("tube_shard_id", "tube-a")),
            event_ts=float(raw["event_ts"]),
            brix_deg=float(raw["brix_deg"]),
            steam_kpa=float(raw["steam_kpa"]),
            htc_wm2k=float(raw["htc_wm2k"]),
            invert_pct=float(raw.get("invert_pct", 0.45)),
            is_washout=bool(raw.get("is_washout", False)),
            is_padding=bool(raw.get("is_padding", False)),
        )
    except (TypeError, ValueError) as exc:
        raise StreamLoadError(f"Invalid numeric telemetry value: {exc}") from exc


class PanStreamLoader:
    """Ingests multi-effect evaporator readings with causal watermark and zero-contribution masking."""

    def __init__(self, sentinel_floor: float = SENTINEL_FLOOR, max_watermark_skew: float = 0.0) -> None:
        self._sentinel_floor = sentinel_floor
        self._max_watermark_skew = max(0.0, max_watermark_skew)
        self._high_watermark: float = 0.0

    @property
    def high_watermark(self) -> float:
        return self._high_watermark

    def _classify_reading(self, reading: PanReading, fence_ts: float) -> MaskedReading:
        if not math.isfinite(reading.event_ts):
            return MaskedReading(reading=reading, is_active=False, mask_reason="sentinel", weight_mask=0.0)
        if reading.is_padding:
            return MaskedReading(reading=reading, is_active=False, mask_reason="padding", weight_mask=0.0)
        if reading.is_washout:
            return MaskedReading(reading=reading, is_active=False, mask_reason="washout", weight_mask=0.0)
        if reading.event_ts > fence_ts + self._max_watermark_skew:
            return MaskedReading(reading=reading, is_active=False, mask_reason="future_watermark", weight_mask=0.0)
        numeric_fields = (reading.brix_deg, reading.steam_kpa, reading.htc_wm2k, reading.invert_pct)
        if any((not math.isfinite(v)) or v <= self._sentinel_floor for v in numeric_fields):
            return MaskedReading(reading=reading, is_active=False, mask_reason="sentinel", weight_mask=0.0)
        return MaskedReading(reading=reading, is_active=True, mask_reason="", weight_mask=1.0)

    def ingest_batch(
        self,
        batch_key: str,
        raw_readings: Iterable[PanReading | dict[str, Any]],
        watermark_ts: float | None = None,
    ) -> BatchWindow:
        """Apply causal watermark fence, mask inactive/padding/washout rows, and canonicalize order."""
        coerced = [coerce_reading(item) for item in raw_readings]
        if watermark_ts is None:
            finite_ts = [r.event_ts for r in coerced if math.isfinite(r.event_ts) and not r.is_padding]
            effective_wm = max(finite_ts) if finite_ts else self._high_watermark
        else:
            effective_wm = float(watermark_ts)
        if not math.isfinite(effective_wm):
            raise StreamLoadError("watermark_ts must be finite")

        ordered = sorted(coerced, key=lambda r: r.canonical_key())
        masked_list: list[MaskedReading] = []
        active_count = 0
        washout_masked = 0
        padding_masked = 0
        sentinel_masked = 0
        future_fenced_ids: list[str] = []

        for reading in ordered:
            classified = self._classify_reading(reading, effective_wm)
            masked_list.append(classified)
            if classified.is_active:
                active_count += 1
            elif classified.mask_reason == "washout":
                washout_masked += 1
            elif classified.mask_reason == "padding":
                padding_masked += 1
            elif classified.mask_reason == "future_watermark":
                future_fenced_ids.append(reading.reading_id)
            else:
                sentinel_masked += 1

        if effective_wm > self._high_watermark:
            self._high_watermark = effective_wm

        report = MaskReport(
            total_received=len(ordered),
            active_count=active_count,
            washout_masked=washout_masked,
            padding_masked=padding_masked,
            sentinel_masked=sentinel_masked,
            future_fenced=len(future_fenced_ids),
            future_fenced_ids=tuple(future_fenced_ids),
        )
        return BatchWindow(
            batch_key=batch_key,
            watermark_ts=effective_wm,
            masked_readings=tuple(masked_list),
            report=report,
        )

    def slice_micro_batches(
        self,
        readings: Sequence[PanReading],
        micro_batch_size: int,
        pad_to_multiple: bool = False,
    ) -> list[list[PanReading]]:
        """Partition a reading stream into fixed micro-batches with optional zero-weight padding."""
        if micro_batch_size <= 0:
            raise StreamLoadError("micro_batch_size must be positive")
        chunks: list[list[PanReading]] = []
        for idx in range(0, len(readings), micro_batch_size):
            chunk = list(readings[idx : idx + micro_batch_size])
            if pad_to_multiple and len(chunk) < micro_batch_size:
                pad_needed = micro_batch_size - len(chunk)
                for p in range(pad_needed):
                    chunk.append(
                        PanReading(
                            reading_id=f"pad-{idx}-{p}",
                            effect_id="PAD",
                            tube_shard_id="pad-shard",
                            event_ts=0.0,
                            brix_deg=999999.0,
                            steam_kpa=999999.0,
                            htc_wm2k=999999.0,
                            invert_pct=99.0,
                            is_washout=False,
                            is_padding=True,
                        )
                    )
            chunks.append(chunk)
        return chunks

    def partition_by_tube_shard(
        self,
        readings: Sequence[PanReading],
    ) -> dict[str, list[PanReading]]:
        """Group readings by physical calandria tube shard id for distributed reduction."""
        shards: dict[str, list[PanReading]] = {}
        for reading in readings:
            shards.setdefault(reading.tube_shard_id, []).append(reading)
        return dict(sorted(shards.items()))
