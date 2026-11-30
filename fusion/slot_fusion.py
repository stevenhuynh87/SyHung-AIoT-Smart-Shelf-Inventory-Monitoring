"""Disagreement-Aware Slot & Shelf Fusion Engine (Milestone M2).

Implements slot-level and single-loadcell shelf-aggregate sensor fusion atop
`fusion.schemas`, `fusion.weight_estimator`, `fusion.disagreement_fusion`, and
`fusion.metrics` without modifying any pre-existing repository files.

Key capabilities:
1. Spatial box-to-slot assignment via `fusion.metrics.compute_iou_matrix` with
   center-in-ROI fallback and explicit out-of-ROI exclusion.
2. Duck-typed interoperability with M1 `FrameSlotAnalysis` / `SlotVisionObservation`
   (zero import coupling with `vision.slot_stream`) as well as `dict` / `Sequence`
   of `SlotVisionInput` and raw `VisionEstimate`.
3. Per-slot (`slot_weights`), single-loadcell shelf-aggregate (`shelf_weight` with
   deterministic lowest-confidence slot attribution), and missing-weight fallback
   fusion modes across all `DisagreementType` states and sensor-offline faults.
4. Explicit conflict signaling (`is_conflict`, `alert_level`, `conflict_reasons`)
   where `STOCK_OUT` never masks active disagreements (`ShelfStatus.ALERT`).
5. Temporal event derivation (`fusion.metrics.derive_inventory_events`) and
   sequence evaluation (`evaluate_counting`, `event_precision_recall_f1`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from fusion.disagreement_fusion import FusionConfig
from fusion.metrics import (
    compute_iou_matrix,
    derive_inventory_events,
    evaluate_counting,
    event_precision_recall_f1,
)
from fusion.schemas import (
    AlertType,
    DetectionBox,
    DisagreementType,
    FusionDecision,
    ShelfAlert,
    ShelfStatus,
    VisionEstimate,
    WeightReading,
    utc_now_iso,
)
from fusion.weight_estimator import WeightCountEstimator, WeightEstimateResult

AlertLevel = Literal["NONE", "WARNING", "RED"]

_ALERT_RANK: dict[str, int] = {"NONE": 0, "WARNING": 1, "RED": 2}

_DISAGREEMENT_PRIORITY: dict[DisagreementType, int] = {
    DisagreementType.FOREIGN_OBJECT_OR_LEANING: 5,
    DisagreementType.WEIGHT_UNSTABLE: 4,
    DisagreementType.VISION_OCCLUSION_SUSPECTED: 3,
    DisagreementType.VISION_OVERCOUNT_OR_LIGHT_SWAP: 2,
    DisagreementType.LOW_CONFIDENCE_VISION: 1,
    DisagreementType.AGREEMENT: 0,
}

__all__ = [
    "AlertLevel",
    "SlotVisionObservationLike",
    "FrameSlotAnalysisLike",
    "SlotConfig",
    "SlotVisionInput",
    "SlotFusionResult",
    "ShelfFusionSnapshot",
    "DisagreementAwareSlotFusionEngine",
]


@runtime_checkable
class SlotVisionObservationLike(Protocol):
    """Duck-typed protocol matching M1 `SlotVisionObservation`."""

    slot_id: str
    product_count: int
    foreign_object_count: int
    confidence: float
    boxes: Sequence[Any]
    camera_online: bool


@runtime_checkable
class FrameSlotAnalysisLike(Protocol):
    """Duck-typed protocol matching M1 `FrameSlotAnalysis`."""

    slots: Sequence[Any]
    vision_estimate: VisionEstimate
    tier: int
    camera_online: bool
    frame_width: int
    frame_height: int


def _is_foreign_box(box: DetectionBox) -> bool:
    """Return True if a detection box represents a foreign object."""
    return int(box.class_id) == 1 or "foreign" in str(box.class_name).strip().lower()


def _sanitize_confidence(conf: Any, default: float = 0.0) -> float:
    """Clamp confidence to finite [0.0, 1.0], returning `default` on NaN/inf/non-numeric."""
    try:
        val = float(conf)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val):
        return float(default)
    return float(max(0.0, min(1.0, val)))


def _is_finite_box(box: DetectionBox) -> bool:
    """Return True if all four box coordinates are finite numbers."""
    try:
        return (
            math.isfinite(float(box.x1))
            and math.isfinite(float(box.y1))
            and math.isfinite(float(box.x2))
            and math.isfinite(float(box.y2))
        )
    except (TypeError, ValueError):
        return False


def _coerce_box(raw: Any) -> DetectionBox:
    """Convert a `DetectionBox`, mapping, or box-like object into a native-scalar `DetectionBox`."""
    if isinstance(raw, Mapping):
        box = DetectionBox.from_dict(dict(raw))
    else:
        box = DetectionBox(
            x1=float(getattr(raw, "x1")),
            y1=float(getattr(raw, "y1")),
            x2=float(getattr(raw, "x2")),
            y2=float(getattr(raw, "y2")),
            confidence=float(getattr(raw, "confidence")),
            class_id=int(getattr(raw, "class_id", 0)),
            class_name=str(getattr(raw, "class_name", "product")),
        )
    return DetectionBox(
        x1=float(box.x1),
        y1=float(box.y1),
        x2=float(box.x2),
        y2=float(box.y2),
        confidence=_sanitize_confidence(box.confidence, default=0.0),
        class_id=int(box.class_id),
        class_name=str(box.class_name),
    )


def _is_finite_weight_reading(reading: WeightReading) -> bool:
    """Return True if `filtered_grams` and `std_grams` are finite numbers."""
    try:
        return math.isfinite(float(reading.filtered_grams)) and math.isfinite(
            float(reading.std_grams)
        )
    except (TypeError, ValueError):
        return False


def _max_alert_level(*levels: AlertLevel) -> AlertLevel:
    """Return highest severity alert level among inputs."""
    best: AlertLevel = "NONE"
    best_rank = 0
    for lvl in levels:
        rank = _ALERT_RANK.get(lvl, 0)
        if rank > best_rank:
            best = lvl
            best_rank = rank
    return best


def _effective_vision_count(slot_v: SlotVisionInput) -> int:
    """Return non-negative visual count (0 whenever camera is offline)."""
    if not slot_v.camera_online:
        return 0
    return max(0, int(slot_v.count))


def _effective_vision_confidence(slot_v: SlotVisionInput) -> float:
    """Compute effective visual confidence C_v in [0.0, 1.0]."""
    if not slot_v.camera_online:
        return 0.0
    eff_count = _effective_vision_count(slot_v)
    try:
        is_finite_conf = math.isfinite(float(slot_v.confidence))
    except (TypeError, ValueError):
        is_finite_conf = False
    if not is_finite_conf:
        return 0.0
    conf = _sanitize_confidence(slot_v.confidence, default=0.0)
    if eff_count == 0 and conf == 0.0:
        return 0.90
    return conf


def _normalize_slot_vision_input(slot_v: SlotVisionInput) -> SlotVisionInput:
    """Sanitize a `SlotVisionInput` for offline cameras, negative counts, non-finite conf/boxes."""
    cam_on = bool(slot_v.camera_online)
    if not cam_on:
        return SlotVisionInput(
            slot_id=str(slot_v.slot_id),
            count=0,
            confidence=0.0,
            foreign_object_count=0,
            tier=int(slot_v.tier),
            camera_online=False,
            boxes=(),
        )
    coerced_boxes = tuple(_coerce_box(b) for b in (slot_v.boxes or ()))
    finite_boxes = tuple(b for b in coerced_boxes if _is_finite_box(b))
    return SlotVisionInput(
        slot_id=str(slot_v.slot_id),
        count=max(0, int(slot_v.count)),
        confidence=round(_sanitize_confidence(slot_v.confidence, default=0.0), 4),
        foreign_object_count=max(0, int(slot_v.foreign_object_count)),
        tier=int(slot_v.tier),
        camera_online=True,
        boxes=finite_boxes,
    )


def _deduplicate_alerts(alerts: Sequence[ShelfAlert]) -> tuple[ShelfAlert, ...]:
    """Preserve order while deduplicating identical `(alert_type, severity, message, shelf_id)`."""
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[ShelfAlert] = []
    for alert in alerts:
        key = (alert.alert_type.value, alert.severity, alert.message, alert.shelf_id)
        if key not in seen:
            seen.add(key)
            unique.append(alert)
    return tuple(unique)


@dataclass(frozen=True)
class SlotConfig:
    """Static physical and geometric configuration for one shelf slot."""

    slot_id: str
    label: str = ""
    roi_xyxy: tuple[float, float, float, float] | None = None
    unit_weight_g: float = 350.0
    tare_offset_g: float = 0.0
    zero_deadband_g: float = 35.0
    low_stock_threshold: int = 1
    capacity: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": str(self.slot_id),
            "label": str(self.label),
            "roi_xyxy": [float(v) for v in self.roi_xyxy] if self.roi_xyxy is not None else None,
            "unit_weight_g": float(self.unit_weight_g),
            "tare_offset_g": float(self.tare_offset_g),
            "zero_deadband_g": float(self.zero_deadband_g),
            "low_stock_threshold": int(self.low_stock_threshold),
            "capacity": int(self.capacity),
        }


@dataclass(frozen=True)
class SlotVisionInput:
    """Normalized per-slot visual observation consumed by the slot fusion engine."""

    slot_id: str
    count: int
    confidence: float
    foreign_object_count: int = 0
    tier: int = 1
    camera_online: bool = True
    boxes: tuple[DetectionBox, ...] = ()

    @classmethod
    def from_vision_estimate(cls, slot_id: str, estimate: VisionEstimate) -> SlotVisionInput:
        """Build a `SlotVisionInput` from a `VisionEstimate` for `slot_id`."""
        sid = str(slot_id).strip()
        if not sid:
            raise ValueError("slot_id must be non-empty.")
        cam_on = bool(estimate.camera_online)
        if not cam_on:
            return cls(
                slot_id=sid,
                count=0,
                confidence=0.0,
                foreign_object_count=0,
                tier=int(estimate.tier),
                camera_online=False,
                boxes=(),
            )
        coerced_boxes = tuple(_coerce_box(b) for b in (estimate.boxes or ()))
        box_foreign = sum(1 for b in coerced_boxes if _is_foreign_box(b))
        boxes = tuple(b for b in coerced_boxes if _is_finite_box(b))
        conf = _sanitize_confidence(estimate.mean_conf, default=0.0)
        return cls(
            slot_id=sid,
            count=max(0, int(estimate.count)),
            confidence=round(conf, 4),
            foreign_object_count=max(max(0, int(estimate.foreign_object_count)), box_foreign),
            tier=int(estimate.tier),
            camera_online=True,
            boxes=boxes,
        )

    @classmethod
    def from_slot_observation(
        cls,
        obs: Any,
        tier: int = 1,
        camera_online: bool | None = None,
    ) -> SlotVisionInput:
        """Duck-typed converter accepting M1 `SlotVisionObservation`, dicts, or `SlotVisionInput`."""
        if isinstance(obs, Mapping):
            sid = str(obs.get("slot_id") or "").strip()
            raw_count = obs.get("count")
            if raw_count is None:
                raw_count = obs.get("product_count")
            if raw_count is None:
                raw_count = 0
            raw_conf = obs.get("confidence")
            if raw_conf is None:
                raw_conf = obs.get("mean_conf")
            if raw_conf is None:
                raw_conf = 0.0
            raw_foreign = obs.get("foreign_object_count")
            if raw_foreign is None:
                raw_foreign = 0
            raw_tier = obs.get("tier")
            raw_cam = obs.get("camera_online", True)
            obs_cam = True if raw_cam is None else bool(raw_cam)
            raw_boxes = obs.get("boxes") or ()
        else:
            sid = str(getattr(obs, "slot_id", None) or "").strip()
            raw_count = getattr(obs, "count", None)
            if raw_count is None:
                raw_count = getattr(obs, "product_count", None)
            if raw_count is None:
                raw_count = 0
            raw_conf = getattr(obs, "confidence", None)
            if raw_conf is None:
                raw_conf = getattr(obs, "mean_conf", None)
            if raw_conf is None:
                raw_conf = 0.0
            raw_foreign = getattr(obs, "foreign_object_count", None)
            if raw_foreign is None:
                raw_foreign = 0
            raw_tier = getattr(obs, "tier", None)
            raw_cam = getattr(obs, "camera_online", True)
            obs_cam = True if raw_cam is None else bool(raw_cam)
            raw_boxes = getattr(obs, "boxes", None) or ()

        if not sid:
            raise ValueError("Slot observation must provide a non-empty slot_id.")

        effective_cam = obs_cam if camera_online is None else (obs_cam and bool(camera_online))
        effective_tier = int(raw_tier) if raw_tier is not None else int(tier)
        if not effective_cam:
            return cls(
                slot_id=sid,
                count=0,
                confidence=0.0,
                foreign_object_count=0,
                tier=effective_tier,
                camera_online=False,
                boxes=(),
            )
        coerced_boxes = tuple(_coerce_box(b) for b in raw_boxes)
        box_foreign = sum(1 for b in coerced_boxes if _is_foreign_box(b))
        boxes = tuple(b for b in coerced_boxes if _is_finite_box(b))
        effective_foreign = max(max(0, int(raw_foreign or 0)), box_foreign)
        effective_conf = _sanitize_confidence(raw_conf, default=0.0)
        return cls(
            slot_id=sid,
            count=max(0, int(raw_count)),
            confidence=round(effective_conf, 4),
            foreign_object_count=effective_foreign,
            tier=effective_tier,
            camera_online=True,
            boxes=boxes,
        )

    def to_dict(self) -> dict[str, Any]:
        coerced_boxes = (_coerce_box(b) for b in self.boxes)
        return {
            "slot_id": str(self.slot_id),
            "count": int(self.count),
            "confidence": _sanitize_confidence(self.confidence, default=0.0),
            "foreign_object_count": int(self.foreign_object_count),
            "tier": int(self.tier),
            "camera_online": bool(self.camera_online),
            "boxes": [cb.to_dict() for cb in coerced_boxes if _is_finite_box(cb)],
        }


@dataclass(frozen=True)
class SlotFusionResult:
    """Per-slot fusion decision, conflict status, and alert breakdown."""

    slot_id: str
    vision_count: int
    weight_count: int | None
    final_count: int
    vision_confidence: float
    weight_confidence: float
    fused_confidence: float
    disagreement_score: float
    disagreement_type: DisagreementType
    is_conflict: bool
    alert_level: AlertLevel
    conflict_reasons: tuple[str, ...]
    shelf_status: ShelfStatus
    event_type: str
    delta_count: int
    alerts: tuple[ShelfAlert, ...]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": str(self.slot_id),
            "vision_count": int(self.vision_count),
            "weight_count": int(self.weight_count) if self.weight_count is not None else None,
            "final_count": int(self.final_count),
            "vision_confidence": float(self.vision_confidence),
            "weight_confidence": float(self.weight_confidence),
            "fused_confidence": float(self.fused_confidence),
            "disagreement_score": float(self.disagreement_score),
            "disagreement_type": self.disagreement_type.value,
            "is_conflict": bool(self.is_conflict),
            "alert_level": str(self.alert_level),
            "conflict_reasons": [str(r) for r in self.conflict_reasons],
            "shelf_status": self.shelf_status.value,
            "event_type": str(self.event_type),
            "delta_count": int(self.delta_count),
            "alerts": [a.to_dict() for a in self.alerts],
            "explanation": str(self.explanation),
        }


@dataclass(frozen=True)
class ShelfFusionSnapshot:
    """Complete shelf-level fusion snapshot with per-slot results and `FusionDecision`."""

    shelf_id: str
    timestamp: str
    total_vision_count: int
    total_weight_count: int
    total_final_count: int
    weight_grams: float
    residual_ratio: float
    is_settled: bool
    has_conflict: bool
    alert_level: AlertLevel
    shelf_status: ShelfStatus
    disagreement_type: DisagreementType
    verification_triggered: bool
    slot_results: tuple[SlotFusionResult, ...]
    alerts: tuple[ShelfAlert, ...]
    shelf_decision: FusionDecision
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shelf_id": str(self.shelf_id),
            "timestamp": str(self.timestamp),
            "total_vision_count": int(self.total_vision_count),
            "total_weight_count": int(self.total_weight_count),
            "total_final_count": int(self.total_final_count),
            "weight_grams": float(self.weight_grams),
            "residual_ratio": float(self.residual_ratio),
            "is_settled": bool(self.is_settled),
            "has_conflict": bool(self.has_conflict),
            "alert_level": str(self.alert_level),
            "shelf_status": self.shelf_status.value,
            "disagreement_type": self.disagreement_type.value,
            "verification_triggered": bool(self.verification_triggered),
            "slot_results": [r.to_dict() for r in self.slot_results],
            "alerts": [a.to_dict() for a in self.alerts],
            "shelf_decision": self.shelf_decision.to_dict(),
            "explanation": str(self.explanation),
        }


@dataclass(frozen=True)
class _KernelOutcome:
    """Internal result of running the single-unit disagreement kernel."""

    disagreement_type: DisagreementType
    final_count: int
    weight_count: int | None
    disagreement_score: float
    vision_confidence: float
    weight_confidence: float
    fused_confidence: float
    is_conflict: bool
    alert_level: AlertLevel
    conflict_reasons: tuple[str, ...]
    alerts: tuple[ShelfAlert, ...]
    explanation: str


class DisagreementAwareSlotFusionEngine:
    """Stateful slot- and shelf-level Disagreement-Aware Sensor Fusion Engine."""

    def __init__(
        self,
        slots: Sequence[SlotConfig] | None = None,
        fusion_config: FusionConfig | None = None,
        shelf_id: str = "shelf_01",
    ) -> None:
        self.shelf_id = str(shelf_id or "shelf_01")
        self.fusion_config = fusion_config or FusionConfig()

        if slots is None:
            resolved_slots = [
                SlotConfig(
                    slot_id=f"slot_{idx + 1:02d}",
                    label=f"Slot {idx + 1}",
                    roi_xyxy=(idx / 3.0, 0.0, (idx + 1) / 3.0, 1.0),
                    unit_weight_g=float(self.fusion_config.unit_weight_g),
                    tare_offset_g=float(self.fusion_config.tare_offset_g),
                    zero_deadband_g=float(self.fusion_config.zero_deadband_g),
                    low_stock_threshold=1,
                    capacity=6,
                )
                for idx in range(3)
            ]
        else:
            if len(slots) == 0:
                raise ValueError("At least one SlotConfig is required.")
            resolved_slots = list(slots)

        seen_ids: set[str] = set()
        for slot in resolved_slots:
            if not str(slot.slot_id).strip():
                raise ValueError("SlotConfig.slot_id must be non-empty.")
            if slot.slot_id in seen_ids:
                raise ValueError(f"Duplicate slot_id detected: {slot.slot_id!r}")
            if (
                isinstance(slot.unit_weight_g, (bool, np.bool_))
                or not math.isfinite(float(slot.unit_weight_g))
                or float(slot.unit_weight_g) <= 0.0
            ):
                raise ValueError(f"Slot {slot.slot_id!r} unit_weight_g must be finite and > 0.")
            if isinstance(slot.tare_offset_g, (bool, np.bool_)) or not math.isfinite(
                float(slot.tare_offset_g)
            ):
                raise ValueError(f"Slot {slot.slot_id!r} tare_offset_g must be finite.")
            if (
                isinstance(slot.zero_deadband_g, (bool, np.bool_))
                or not math.isfinite(float(slot.zero_deadband_g))
                or float(slot.zero_deadband_g) < 0.0
            ):
                raise ValueError(f"Slot {slot.slot_id!r} zero_deadband_g must be finite and >= 0.")
            if slot.roi_xyxy is not None:
                if (
                    isinstance(slot.roi_xyxy, (str, bytes, bytearray))
                    or len(slot.roi_xyxy) != 4
                    or any(isinstance(coord, (bool, np.bool_)) for coord in slot.roi_xyxy)
                    or not all(math.isfinite(float(coord)) for coord in slot.roi_xyxy)
                ):
                    raise ValueError(
                        f"Slot {slot.slot_id!r} roi_xyxy must contain 4 finite non-boolean coordinates."
                    )
            if isinstance(slot.low_stock_threshold, (bool, np.bool_)) or slot.low_stock_threshold < 0:
                raise ValueError(f"Slot {slot.slot_id!r} low_stock_threshold must be >= 0.")
            if isinstance(slot.capacity, (bool, np.bool_)) or slot.capacity < 0:
                raise ValueError(f"Slot {slot.slot_id!r} capacity must be >= 0.")
            seen_ids.add(slot.slot_id)

        self.slots: tuple[SlotConfig, ...] = tuple(resolved_slots)
        self._slot_map: dict[str, SlotConfig] = {s.slot_id: s for s in self.slots}
        self._slot_estimators: dict[str, WeightCountEstimator] = {
            s.slot_id: WeightCountEstimator(
                unit_weight_g=s.unit_weight_g,
                tare_offset_g=s.tare_offset_g,
                zero_deadband_g=s.zero_deadband_g,
                max_residual_ratio=self.fusion_config.residual_anomaly_threshold,
            )
            for s in self.slots
        }
        self._shelf_estimator = WeightCountEstimator(
            unit_weight_g=self.fusion_config.unit_weight_g,
            tare_offset_g=self.fusion_config.tare_offset_g,
            zero_deadband_g=self.fusion_config.zero_deadband_g,
            max_residual_ratio=self.fusion_config.residual_anomaly_threshold,
        )
        self._prev_slot_counts: dict[str, int] = {}
        self._prev_shelf_counts: dict[str, int] = {}

    def reset_state(self) -> None:
        """Clear tracked per-slot and per-shelf inventory count history."""
        self._prev_slot_counts.clear()
        self._prev_shelf_counts.clear()

    def _resolve_pixel_rois(self, frame_width: int, frame_height: int) -> list[tuple[float, float, float, float]]:
        """Convert slot ROIs (None, normalized [0, 1], or pixels) into canonical pixel xyxy."""
        m = len(self.slots)
        pixel_rois: list[tuple[float, float, float, float]] = []
        for idx, slot in enumerate(self.slots):
            raw = slot.roi_xyxy if slot.roi_xyxy is not None else (idx / m, 0.0, (idx + 1) / m, 1.0)
            x1, y1, x2, y2 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
            if 0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0:
                rx1, ry1, rx2, ry2 = (
                    x1 * float(frame_width),
                    y1 * float(frame_height),
                    x2 * float(frame_width),
                    y2 * float(frame_height),
                )
            else:
                rx1, ry1, rx2, ry2 = x1, y1, x2, y2
            pixel_rois.append((min(rx1, rx2), min(ry1, ry2), max(rx1, rx2), max(ry1, ry2)))
        return pixel_rois

    def assign_boxes_to_slots(
        self,
        estimate: VisionEstimate,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, SlotVisionInput]:
        """Assign `VisionEstimate.boxes` to configured slots via `compute_iou_matrix` + center-in-ROI fallback."""
        if (
            isinstance(frame_width, bool)
            or isinstance(frame_height, bool)
            or not math.isfinite(float(frame_width))
            or not math.isfinite(float(frame_height))
            or float(frame_width) <= 0.0
            or float(frame_height) <= 0.0
        ):
            raise ValueError("frame_width and frame_height must be finite and positive.")

        m = len(self.slots)
        if m == 0:
            return {}

        tier = int(estimate.tier)
        if not estimate.camera_online:
            return {
                slot.slot_id: SlotVisionInput(
                    slot_id=slot.slot_id,
                    count=0,
                    confidence=0.0,
                    foreign_object_count=0,
                    tier=tier,
                    camera_online=False,
                    boxes=(),
                )
                for slot in self.slots
            }

        coerced_all = tuple(_coerce_box(b) for b in (estimate.boxes or ()))
        boxes = tuple(b for b in coerced_all if _is_finite_box(b))
        if len(boxes) == 0:
            total_prod = max(0, int(estimate.count))
            total_foreign = max(
                max(0, int(estimate.foreign_object_count)),
                sum(1 for b in coerced_all if _is_foreign_box(b)),
            )
            q_p, r_p = divmod(total_prod, m)
            q_f, r_f = divmod(total_foreign, m)
            est_conf = round(_sanitize_confidence(estimate.mean_conf, default=0.0), 4)
            out: dict[str, SlotVisionInput] = {}
            for idx, slot in enumerate(self.slots):
                c_p = q_p + (1 if idx < r_p else 0)
                c_f = q_f + (1 if idx < r_f else 0)
                out[slot.slot_id] = SlotVisionInput(
                    slot_id=slot.slot_id,
                    count=c_p,
                    confidence=est_conf if c_p > 0 else 0.90,
                    foreign_object_count=c_f,
                    tier=tier,
                    camera_online=True,
                    boxes=(),
                )
            return out

        pixel_rois = self._resolve_pixel_rois(frame_width, frame_height)
        det_arr = np.asarray(
            [
                [
                    min(float(b.x1), float(b.x2)),
                    min(float(b.y1), float(b.y2)),
                    max(float(b.x1), float(b.x2)),
                    max(float(b.y1), float(b.y2)),
                ]
                for b in boxes
            ],
            dtype=np.float64,
        )
        roi_arr = np.asarray(pixel_rois, dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            iou_matrix = compute_iou_matrix(det_arr, roi_arr, box_format="xyxy")

        assigned: dict[str, list[DetectionBox]] = {slot.slot_id: [] for slot in self.slots}
        for i, box in enumerate(boxes):
            row = iou_matrix[i]
            best_j = int(np.argmax(row))
            best_iou = float(row[best_j])
            assigned_idx: int | None = None
            if best_iou > 0.0:
                assigned_idx = best_j
            else:
                cx = 0.5 * (float(box.x1) + float(box.x2))
                cy = 0.5 * (float(box.y1) + float(box.y2))
                for j, (rx1, ry1, rx2, ry2) in enumerate(pixel_rois):
                    if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                        assigned_idx = j
                        break
            if assigned_idx is not None:
                assigned[self.slots[assigned_idx].slot_id].append(box)

        slot_confs: list[float] = []
        slot_prod_counts: list[int] = []
        slot_foreign_counts: list[int] = []
        for slot in self.slots:
            slot_boxes = assigned[slot.slot_id]
            foreign_boxes = [b for b in slot_boxes if _is_foreign_box(b)]
            product_boxes = [b for b in slot_boxes if not _is_foreign_box(b)]
            if product_boxes:
                mean_box_conf = float(
                    np.mean(
                        [
                            _sanitize_confidence(b.confidence, default=0.0)
                            for b in product_boxes
                        ]
                    )
                )
                conf = round(_sanitize_confidence(mean_box_conf, default=0.0), 4)
            else:
                conf = 0.90
            slot_confs.append(conf)
            slot_prod_counts.append(len(product_boxes))
            slot_foreign_counts.append(len(foreign_boxes))

        total_expected_foreign = max(
            max(0, int(estimate.foreign_object_count)),
            sum(1 for b in coerced_all if _is_foreign_box(b)),
        )
        residual_foreign = max(0, total_expected_foreign - sum(slot_foreign_counts))
        if residual_foreign > 0:
            ranked_slots = sorted(range(m), key=lambda idx: (slot_confs[idx], idx))
            for k in range(residual_foreign):
                slot_foreign_counts[ranked_slots[k % m]] += 1

        result: dict[str, SlotVisionInput] = {}
        for idx, slot in enumerate(self.slots):
            result[slot.slot_id] = SlotVisionInput(
                slot_id=slot.slot_id,
                count=slot_prod_counts[idx],
                confidence=slot_confs[idx],
                foreign_object_count=slot_foreign_counts[idx],
                tier=tier,
                camera_online=True,
                boxes=tuple(assigned[slot.slot_id]),
            )
        return result

    def _normalize_slot_inputs(
        self,
        slot_inputs: Any,
        default_tier: int = 1,
    ) -> tuple[dict[str, SlotVisionInput], str | None, tuple[int, int] | None, int, str | None]:
        """Normalize `FrameSlotAnalysisLike`, dict, Sequence, or VisionEstimate into slot map + metadata."""
        image_path: str | None = None
        frame_size: tuple[int, int] | None = None
        frame_foreign_total = 0
        input_timestamp: str | None = None
        default_cam_online = True
        raw_map: dict[str, SlotVisionInput] = {}

        if isinstance(slot_inputs, VisionEstimate):
            image_path = slot_inputs.image_path
            input_timestamp = slot_inputs.timestamp
            default_tier = int(slot_inputs.tier)
            default_cam_online = bool(slot_inputs.camera_online)
            frame_foreign_total = (
                0 if not default_cam_online else max(0, int(slot_inputs.foreign_object_count))
            )
            if slot_inputs.boxes:
                finite_boxes = [
                    cb
                    for cb in (_coerce_box(b) for b in slot_inputs.boxes)
                    if _is_finite_box(cb)
                ]
                if finite_boxes:
                    fw = max(
                        640,
                        int(max(max(float(b.x1), float(b.x2)) for b in finite_boxes) + 1.0),
                    )
                    fh = max(
                        480,
                        int(max(max(float(b.y1), float(b.y2)) for b in finite_boxes) + 1.0),
                    )
                else:
                    fw, fh = self._infer_frame_size_from_rois()
                frame_size = (fw, fh)
                raw_map = self.assign_boxes_to_slots(slot_inputs, fw, fh)
            elif len(self.slots) == 1:
                sid = self.slots[0].slot_id
                raw_map = {sid: SlotVisionInput.from_vision_estimate(sid, slot_inputs)}
            else:
                fw, fh = self._infer_frame_size_from_rois()
                raw_map = self.assign_boxes_to_slots(slot_inputs, fw, fh)
        elif not isinstance(slot_inputs, (Mapping, Sequence)) and hasattr(slot_inputs, "slots"):
            frame_tier = int(getattr(slot_inputs, "tier", default_tier))
            default_tier = frame_tier
            default_cam_online = bool(getattr(slot_inputs, "camera_online", True))
            fw = int(getattr(slot_inputs, "frame_width", 0) or 0)
            fh = int(getattr(slot_inputs, "frame_height", 0) or 0)
            if fw > 0 and fh > 0:
                frame_size = (fw, fh)
            frame_est = getattr(slot_inputs, "vision_estimate", None)
            if frame_est is not None:
                image_path = getattr(frame_est, "image_path", None)
                frame_foreign_total = (
                    0
                    if not default_cam_online
                    else max(0, int(getattr(frame_est, "foreign_object_count", 0) or 0))
                )
            if image_path is None and getattr(slot_inputs, "source_type", None) == "image_dir":
                source_uri = getattr(slot_inputs, "source_uri", None)
                image_path = str(source_uri) if source_uri else None
            ts_attr = getattr(slot_inputs, "timestamp", None)
            if ts_attr:
                input_timestamp = str(ts_attr)

            raw_slots = getattr(slot_inputs, "slots", ()) or ()
            if raw_slots:
                for obs in raw_slots:
                    sv = SlotVisionInput.from_slot_observation(
                        obs,
                        tier=frame_tier,
                        camera_online=default_cam_online,
                    )
                    if sv.slot_id not in self._slot_map:
                        raise ValueError(f"Unknown slot_id {sv.slot_id!r} in FrameSlotAnalysis.")
                    if sv.slot_id in raw_map:
                        raise ValueError(f"Duplicate slot_id {sv.slot_id!r} in FrameSlotAnalysis.")
                    raw_map[sv.slot_id] = sv
            elif frame_est is not None and default_cam_online and fw > 0 and fh > 0:
                raw_map = self.assign_boxes_to_slots(frame_est, fw, fh)
            elif frame_est is not None and default_cam_online and len(self.slots) == 1:
                sid = self.slots[0].slot_id
                raw_map = {sid: SlotVisionInput.from_vision_estimate(sid, frame_est)}
        elif isinstance(slot_inputs, Mapping):
            for key, val in slot_inputs.items():
                sid = str(key).strip()
                if sid not in self._slot_map:
                    raise ValueError(f"Unknown slot_id {sid!r} in slot_inputs mapping.")
                if isinstance(val, SlotVisionInput):
                    if val.slot_id != sid:
                        raise ValueError(
                            f"SlotVisionInput.slot_id ({val.slot_id!r}) mismatches dict key ({sid!r})."
                        )
                    raw_map[sid] = val
                elif isinstance(val, VisionEstimate):
                    raw_map[sid] = SlotVisionInput.from_vision_estimate(sid, val)
                else:
                    sv = SlotVisionInput.from_slot_observation(val, tier=default_tier)
                    if sv.slot_id != sid:
                        raise ValueError(
                            f"Observation slot_id ({sv.slot_id!r}) mismatches dict key ({sid!r})."
                        )
                    raw_map[sid] = sv
        elif isinstance(slot_inputs, Sequence) and not isinstance(slot_inputs, (str, bytes)):
            for item in slot_inputs:
                if isinstance(item, SlotVisionInput):
                    sv = item
                else:
                    sv = SlotVisionInput.from_slot_observation(item, tier=default_tier)
                if sv.slot_id not in self._slot_map:
                    raise ValueError(f"Unknown slot_id {sv.slot_id!r} in slot_inputs sequence.")
                if sv.slot_id in raw_map:
                    raise ValueError(f"Duplicate slot_id {sv.slot_id!r} in slot_inputs sequence.")
                raw_map[sv.slot_id] = sv
        else:
            raise TypeError(
                "slot_inputs must be FrameSlotAnalysisLike, dict[str, SlotVisionInput], "
                "Sequence[SlotVisionInput], or VisionEstimate."
            )

        aligned: dict[str, SlotVisionInput] = {}
        for slot in self.slots:
            if slot.slot_id in raw_map:
                aligned[slot.slot_id] = _normalize_slot_vision_input(raw_map[slot.slot_id])
            else:
                aligned[slot.slot_id] = SlotVisionInput(
                    slot_id=slot.slot_id,
                    count=0,
                    confidence=0.90 if default_cam_online else 0.0,
                    foreign_object_count=0,
                    tier=default_tier,
                    camera_online=default_cam_online,
                    boxes=(),
                )
        return aligned, image_path, frame_size, frame_foreign_total, input_timestamp

    def _infer_frame_size_from_rois(self) -> tuple[int, int]:
        """Infer pixel frame dimensions from pixel ROIs if present, else default 640x480."""
        max_x = 640.0
        max_y = 480.0
        for slot in self.slots:
            if slot.roi_xyxy is not None:
                x1, y1, x2, y2 = (float(v) for v in slot.roi_xyxy)
                if max(x1, y1, x2, y2) > 1.0:
                    max_x = max(max_x, x1, x2)
                    max_y = max(max_y, y1, y2)
        return int(round(max_x)), int(round(max_y))

    def _reconcile_boxless_tier2(
        self,
        t2: VisionEstimate,
        current_map: dict[str, SlotVisionInput],
    ) -> dict[str, SlotVisionInput]:
        """Deterministically reconcile a boxless Tier-2 `VisionEstimate` across multiple slots."""
        tier = int(t2.tier)
        cam_on = bool(t2.camera_online)
        if not cam_on:
            return {
                slot.slot_id: SlotVisionInput(
                    slot_id=slot.slot_id,
                    count=0,
                    confidence=0.0,
                    foreign_object_count=0,
                    tier=tier,
                    camera_online=False,
                    boxes=(),
                )
                for slot in self.slots
            }

        counts = {s.slot_id: _effective_vision_count(current_map[s.slot_id]) for s in self.slots}
        foreigns = {s.slot_id: max(0, int(current_map[s.slot_id].foreign_object_count)) for s in self.slots}
        target_total = max(0, int(t2.count))
        curr_total = sum(counts.values())
        delta = target_total - curr_total

        ranked = sorted(
            enumerate(self.slots),
            key=lambda pair: (_effective_vision_confidence(current_map[pair[1].slot_id]), pair[0]),
        )

        if delta > 0:
            idx_pos = 0
            while delta > 0 and ranked:
                _, slot = ranked[idx_pos % len(ranked)]
                counts[slot.slot_id] += 1
                delta -= 1
                idx_pos += 1
        elif delta < 0:
            remaining = -delta
            while remaining > 0:
                progressed = False
                for _, slot in ranked:
                    if counts[slot.slot_id] > 0:
                        counts[slot.slot_id] -= 1
                        remaining -= 1
                        progressed = True
                        if remaining == 0:
                            break
                if not progressed:
                    break

        t2_foreign = max(0, int(t2.foreign_object_count))
        curr_foreign_total = sum(foreigns.values())
        if t2_foreign > curr_foreign_total and ranked:
            foreigns[ranked[0][1].slot_id] += t2_foreign - curr_foreign_total
        elif t2_foreign == 0:
            foreigns = {s.slot_id: 0 for s in self.slots}
        elif t2_foreign < curr_foreign_total:
            excess = curr_foreign_total - t2_foreign
            for _, slot in ranked:
                if excess <= 0:
                    break
                if foreigns[slot.slot_id] > 0:
                    drop = min(excess, foreigns[slot.slot_id])
                    foreigns[slot.slot_id] -= drop
                    excess -= drop

        mean_conf = round(_sanitize_confidence(t2.mean_conf, default=0.0), 4)
        out: dict[str, SlotVisionInput] = {}
        for slot in self.slots:
            c = counts[slot.slot_id]
            f_cnt = foreigns[slot.slot_id]
            orig_boxes = current_map[slot.slot_id].boxes
            if t2_foreign == 0:
                slot_boxes = tuple(b for b in orig_boxes if not _is_foreign_box(b))
            elif f_cnt < sum(1 for b in orig_boxes if _is_foreign_box(b)):
                kept_foreign = 0
                trimmed: list[DetectionBox] = []
                for b in orig_boxes:
                    if _is_foreign_box(b):
                        if kept_foreign < f_cnt:
                            trimmed.append(b)
                            kept_foreign += 1
                    else:
                        trimmed.append(b)
                slot_boxes = tuple(trimmed)
            else:
                slot_boxes = orig_boxes
            out[slot.slot_id] = SlotVisionInput(
                slot_id=slot.slot_id,
                count=c,
                confidence=mean_conf if c > 0 else 0.90,
                foreign_object_count=f_cnt,
                tier=tier,
                camera_online=True,
                boxes=slot_boxes,
            )
        return out

    def _run_core_kernel(
        self,
        *,
        vision_count: int,
        vision_conf: float,
        foreign_count: int,
        camera_online: bool,
        weight_reading: WeightReading,
        weight_est: WeightEstimateResult,
        prev_count: int | None,
        entity_id: str,
    ) -> _KernelOutcome:
        """Execute strict priority kernel for one unit (slot or shelf aggregate)."""
        n_v = max(0, int(vision_count)) if camera_online else 0
        c_v = _sanitize_confidence(vision_conf, default=0.0) if camera_online else 0.0
        has_foreign = int(foreign_count) > 0
        cam_on = bool(camera_online)
        weight_finite = _is_finite_weight_reading(weight_reading)
        sen_on = bool(weight_reading.sensor_online) and weight_finite

        n_w = int(weight_est.estimated_count) if sen_on else 0
        c_w = float(weight_est.confidence) if sen_on else 0.0
        d_t = float(abs(n_v - n_w))
        tau_d = float(self.fusion_config.disagreement_threshold)
        tau_c = float(self.fusion_config.vision_conf_threshold)

        alerts: list[ShelfAlert] = []

        # Priority 1: Both camera and weight sensor offline
        if not cam_on and not sen_on:
            final_count = int(prev_count) if prev_count is not None else 0
            reasons_p1 = ["BOTH_SENSORS_OFFLINE"]
            if not weight_finite:
                reasons_p1.append("NON_FINITE_WEIGHT")
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.SENSOR_OFFLINE,
                    severity="CRITICAL",
                    message=f"Both camera and weight sensor are offline for {entity_id}.",
                    shelf_id=entity_id,
                )
            )
            return _KernelOutcome(
                disagreement_type=DisagreementType.WEIGHT_UNSTABLE,
                final_count=final_count,
                weight_count=None,
                disagreement_score=1.0,
                vision_confidence=0.0,
                weight_confidence=0.0,
                fused_confidence=0.0,
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=tuple(reasons_p1),
                alerts=tuple(alerts),
                explanation=(
                    f"Both sensors offline for {entity_id}; holding previous count ({final_count})."
                ),
            )

        # Priority 2: Camera online, weight sensor offline (or non-finite weight)
        if cam_on and not sen_on:
            if not weight_finite:
                dtype = DisagreementType.WEIGHT_UNSTABLE
            elif has_foreign:
                dtype = DisagreementType.FOREIGN_OBJECT_OR_LEANING
            elif c_v < tau_c and n_v > 0:
                dtype = DisagreementType.LOW_CONFIDENCE_VISION
            else:
                dtype = DisagreementType.WEIGHT_UNSTABLE

            reasons: list[str] = ["WEIGHT_SENSOR_OFFLINE"]
            if not weight_finite:
                reasons.append("NON_FINITE_WEIGHT")
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.SENSOR_OFFLINE,
                    severity="CRITICAL",
                    message=(
                        f"Weight sensor {'invalid/non-finite' if not weight_finite else 'offline'} "
                        f"for {entity_id}; using vision count ({n_v})."
                    ),
                    shelf_id=entity_id,
                )
            )
            if has_foreign:
                reasons.append("FOREIGN_OBJECT")
                alerts.append(
                    ShelfAlert(
                        alert_type=AlertType.FOREIGN_OBJECT,
                        severity="WARNING",
                        message=f"Camera detected {foreign_count} foreign object(s) on {entity_id}.",
                        shelf_id=entity_id,
                    )
                )
            return _KernelOutcome(
                disagreement_type=dtype,
                final_count=n_v,
                weight_count=None,
                disagreement_score=1.0,
                vision_confidence=round(c_v, 4),
                weight_confidence=0.0,
                fused_confidence=round(0.5 * c_v, 4),
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=tuple(reasons),
                alerts=tuple(alerts),
                explanation=(
                    f"Weight sensor offline for {entity_id}; falling back to vision ({n_v})."
                ),
            )

        # Priority 3: Camera offline, weight sensor online
        if not cam_on and sen_on:
            unsettled = not bool(weight_est.is_settled)
            dtype = DisagreementType.WEIGHT_UNSTABLE if unsettled else DisagreementType.LOW_CONFIDENCE_VISION
            final_count = (
                int(prev_count)
                if (unsettled and prev_count is not None)
                else n_w
            )
            reasons = ["CAMERA_OFFLINE"]
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.SENSOR_OFFLINE,
                    severity="CRITICAL",
                    message=f"Camera offline for {entity_id}; using weight estimate ({final_count}).",
                    shelf_id=entity_id,
                )
            )
            if unsettled:
                reasons.append("WEIGHT_UNSTABLE")
            if weight_est.is_anomalous_multiple:
                reasons.append("ANOMALOUS_WEIGHT_RESIDUAL")
            if unsettled or weight_est.is_anomalous_multiple:
                alerts.append(
                    ShelfAlert(
                        alert_type=AlertType.WEIGHT_ANOMALY,
                        severity="WARNING",
                        message=(
                            f"Weight anomaly while camera offline on {entity_id} "
                            f"(settled={weight_est.is_settled}, r_w={weight_est.residual_ratio:.2f})."
                        ),
                        shelf_id=entity_id,
                    )
                )
            mult = 0.30 if unsettled else 0.65
            return _KernelOutcome(
                disagreement_type=dtype,
                final_count=final_count,
                weight_count=n_w,
                disagreement_score=1.0,
                vision_confidence=0.0,
                weight_confidence=round(c_w, 4),
                fused_confidence=round(c_w * mult, 4),
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=tuple(reasons),
                alerts=tuple(alerts),
                explanation=(
                    f"Camera offline for {entity_id}; relying on weight sensor "
                    f"(count={final_count}, C_w={c_w:.2f})."
                ),
            )

        # Priority 4a: Both online, weight unsettled
        if not weight_est.is_settled:
            is_conflict = (d_t > tau_d) or has_foreign
            alert_level: AlertLevel = "RED" if has_foreign else "WARNING"
            reasons = []
            if is_conflict:
                reasons.append("WEIGHT_UNSTABLE")
                if d_t > tau_d:
                    reasons.append("COUNT_MISMATCH")
                if has_foreign:
                    reasons.append("FOREIGN_OBJECT")
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.WEIGHT_ANOMALY,
                    severity="WARNING",
                    message=(
                        f"Loadcell unsettled on {entity_id} (std={weight_reading.std_grams:.1f}g); "
                        f"holding vision count ({n_v})."
                    ),
                    shelf_id=entity_id,
                )
            )
            if has_foreign:
                alerts.append(
                    ShelfAlert(
                        alert_type=AlertType.FOREIGN_OBJECT,
                        severity="WARNING",
                        message=f"Foreign object ({foreign_count}) detected on {entity_id}.",
                        shelf_id=entity_id,
                    )
                )
            return _KernelOutcome(
                disagreement_type=DisagreementType.WEIGHT_UNSTABLE,
                final_count=n_v,
                weight_count=n_w,
                disagreement_score=round(d_t, 3),
                vision_confidence=round(c_v, 4),
                weight_confidence=round(c_w, 4),
                fused_confidence=round(0.8 * c_v + 0.2 * c_w, 4),
                is_conflict=is_conflict,
                alert_level=alert_level,
                conflict_reasons=tuple(reasons),
                alerts=tuple(alerts),
                explanation=(
                    f"Weight unsettled on {entity_id} (std={weight_reading.std_grams:.1f}g); "
                    f"holding vision count={n_v}."
                ),
            )

        # Priority 4b: Foreign object or anomalous weight multiple
        if has_foreign or weight_est.is_anomalous_multiple:
            reasons = []
            if has_foreign:
                reasons.append("FOREIGN_OBJECT")
                alerts.append(
                    ShelfAlert(
                        alert_type=AlertType.FOREIGN_OBJECT,
                        severity="WARNING",
                        message=f"Foreign object ({foreign_count}) detected on {entity_id}.",
                        shelf_id=entity_id,
                    )
                )
            if weight_est.is_anomalous_multiple:
                reasons.append("ANOMALOUS_WEIGHT_RESIDUAL")
            if d_t > tau_d:
                reasons.append("COUNT_MISMATCH")
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="CRITICAL",
                    message=(
                        f"Foreign object or leaning load conflict on {entity_id}: "
                        f"Vision={n_v}, Weight={weight_est.net_grams:.0f}g (r_w={weight_est.residual_ratio:.2f})."
                    ),
                    shelf_id=entity_id,
                )
            )
            mult = 0.85 if weight_est.is_anomalous_multiple else 0.90
            return _KernelOutcome(
                disagreement_type=DisagreementType.FOREIGN_OBJECT_OR_LEANING,
                final_count=n_v,
                weight_count=n_w,
                disagreement_score=round(d_t, 3),
                vision_confidence=round(c_v, 4),
                weight_confidence=round(c_w, 4),
                fused_confidence=round(c_v * mult, 4),
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=tuple(reasons),
                alerts=tuple(alerts),
                explanation=(
                    f"Foreign object / non-multiple weight residual on {entity_id} "
                    f"(r_w={weight_est.residual_ratio:.2f}); selecting vision count={n_v}."
                ),
            )

        # Priority 4c: Counts agree within threshold
        if d_t <= tau_d:
            if c_v < tau_c and n_v > 0:
                return _KernelOutcome(
                    disagreement_type=DisagreementType.LOW_CONFIDENCE_VISION,
                    final_count=n_w,
                    weight_count=n_w,
                    disagreement_score=round(d_t, 3),
                    vision_confidence=round(c_v, 4),
                    weight_confidence=round(c_w, 4),
                    fused_confidence=round(max(c_v, c_w) * 0.85, 4),
                    is_conflict=False,
                    alert_level="WARNING",
                    conflict_reasons=(),
                    alerts=(),
                    explanation=(
                        f"Low-confidence vision (C_v={c_v:.2f} < {tau_c:.2f}) on {entity_id} "
                        f"corroborated by settled weight ({n_w})."
                    ),
                )
            return _KernelOutcome(
                disagreement_type=DisagreementType.AGREEMENT,
                final_count=n_v,
                weight_count=n_w,
                disagreement_score=round(d_t, 3),
                vision_confidence=round(c_v, 4),
                weight_confidence=round(c_w, 4),
                fused_confidence=round(min(1.0, 1.0 - (1.0 - c_v) * (1.0 - c_w)), 4),
                is_conflict=False,
                alert_level="NONE",
                conflict_reasons=(),
                alerts=(),
                explanation=(
                    f"Vision ({n_v}) and weight ({n_w}) agree on {entity_id} "
                    f"(C_v={c_v:.2f}, C_w={c_w:.2f})."
                ),
            )

        # Priority 4d: Weight > Vision -> Occlusion suspected
        if n_w > n_v:
            eff_cw = c_w * (1.35 if not weight_est.is_anomalous_multiple else 0.8)
            denom = max(1e-6, c_v + eff_cw)
            final_count = int(round((c_v * n_v + eff_cw * n_w) / denom))
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="CRITICAL",
                    message=(
                        f"Occlusion suspected on {entity_id}: Vision={n_v} < Weight={n_w} "
                        f"({weight_est.net_grams:.0f}g); fused={final_count}."
                    ),
                    shelf_id=entity_id,
                )
            )
            return _KernelOutcome(
                disagreement_type=DisagreementType.VISION_OCCLUSION_SUSPECTED,
                final_count=final_count,
                weight_count=n_w,
                disagreement_score=round(d_t, 3),
                vision_confidence=round(c_v, 4),
                weight_confidence=round(c_w, 4),
                fused_confidence=round(min(1.0, (0.4 * c_v + 0.6 * min(1.0, eff_cw)) * 0.85), 4),
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=("VISION_OCCLUSION_SUSPECTED",),
                alerts=tuple(alerts),
                explanation=(
                    f"Occlusion suspected on {entity_id}: Vision={n_v} (C_v={c_v:.2f}) < "
                    f"Weight={n_w} (C_w={c_w:.2f}); fused count={final_count}."
                ),
            )

        # Priority 4e: Vision > Weight -> Overcount or light swap
        denom = max(1e-6, c_v + c_w)
        final_count = int(round((c_v * n_v + c_w * n_w) / denom))
        alerts.append(
            ShelfAlert(
                alert_type=AlertType.DISAGREEMENT_ALERT,
                severity="CRITICAL",
                message=(
                    f"Overcount or light swap on {entity_id}: Vision={n_v} > Weight={n_w} "
                    f"({weight_est.net_grams:.0f}g); fused={final_count}."
                ),
                shelf_id=entity_id,
            )
        )
        return _KernelOutcome(
            disagreement_type=DisagreementType.VISION_OVERCOUNT_OR_LIGHT_SWAP,
            final_count=final_count,
            weight_count=n_w,
            disagreement_score=round(d_t, 3),
            vision_confidence=round(c_v, 4),
            weight_confidence=round(c_w, 4),
            fused_confidence=round(max(c_v, c_w) * 0.70, 4),
            is_conflict=True,
            alert_level="RED",
            conflict_reasons=("VISION_OVERCOUNT_OR_LIGHT_SWAP",),
            alerts=tuple(alerts),
            explanation=(
                f"Vision ({n_v}) exceeds weight ({n_w}) on {entity_id}; "
                f"fused count={final_count}."
            ),
        )

    def _run_missing_weight_kernel(
        self,
        *,
        slot_v: SlotVisionInput,
        prev_count: int | None,
        foreign_count_override: int | None = None,
    ) -> _KernelOutcome:
        """Fallback kernel for a slot when no weight reading is available."""
        n_v = _effective_vision_count(slot_v)
        cam_on = bool(slot_v.camera_online)
        c_v = _effective_vision_confidence(slot_v)
        foreign_count = max(
            int(slot_v.foreign_object_count),
            sum(1 for b in slot_v.boxes if _is_foreign_box(b)),
            int(foreign_count_override or 0),
        )
        has_foreign = foreign_count > 0
        tau_c = float(self.fusion_config.vision_conf_threshold)
        sid = slot_v.slot_id

        if not cam_on:
            final_count = int(prev_count) if prev_count is not None else 0
            alert = ShelfAlert(
                alert_type=AlertType.SENSOR_OFFLINE,
                severity="CRITICAL",
                message=f"Camera offline and weight missing for {sid}; holding count={final_count}.",
                shelf_id=sid,
            )
            return _KernelOutcome(
                disagreement_type=DisagreementType.WEIGHT_UNSTABLE,
                final_count=final_count,
                weight_count=None,
                disagreement_score=1.0,
                vision_confidence=0.0,
                weight_confidence=0.0,
                fused_confidence=0.0,
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=("CAMERA_OFFLINE", "WEIGHT_MISSING"),
                alerts=(alert,),
                explanation=f"Camera offline and no weight reading for {sid}; holding count={final_count}.",
            )

        if has_foreign:
            alerts = (
                ShelfAlert(
                    alert_type=AlertType.FOREIGN_OBJECT,
                    severity="WARNING",
                    message=f"Foreign object ({foreign_count}) detected on {sid} (weight missing).",
                    shelf_id=sid,
                ),
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="CRITICAL",
                    message=f"Foreign object conflict on {sid} with missing weight.",
                    shelf_id=sid,
                ),
            )
            return _KernelOutcome(
                disagreement_type=DisagreementType.FOREIGN_OBJECT_OR_LEANING,
                final_count=n_v,
                weight_count=None,
                disagreement_score=0.0,
                vision_confidence=round(c_v, 4),
                weight_confidence=0.0,
                fused_confidence=round(c_v * 0.85, 4),
                is_conflict=True,
                alert_level="RED",
                conflict_reasons=("FOREIGN_OBJECT",),
                alerts=alerts,
                explanation=f"Foreign object detected on {sid} without weight reading; count={n_v}.",
            )

        if c_v < tau_c and n_v > 0:
            return _KernelOutcome(
                disagreement_type=DisagreementType.LOW_CONFIDENCE_VISION,
                final_count=n_v,
                weight_count=None,
                disagreement_score=0.0,
                vision_confidence=round(c_v, 4),
                weight_confidence=0.0,
                fused_confidence=round(c_v * 0.75, 4),
                is_conflict=False,
                alert_level="WARNING",
                conflict_reasons=(),
                alerts=(),
                explanation=f"Low-confidence vision on {sid} (C_v={c_v:.2f}) without weight corroboration.",
            )

        return _KernelOutcome(
            disagreement_type=DisagreementType.AGREEMENT,
            final_count=n_v,
            weight_count=None,
            disagreement_score=0.0,
            vision_confidence=round(c_v, 4),
            weight_confidence=0.0,
            fused_confidence=round(c_v * 0.85, 4),
            is_conflict=False,
            alert_level="NONE",
            conflict_reasons=(),
            alerts=(),
            explanation=f"Vision-only estimate on {sid} (weight missing): count={n_v}, C_v={c_v:.2f}.",
        )

    @staticmethod
    def _apply_stock_and_status(
        *,
        final_count: int,
        low_stock_threshold: int,
        is_conflict: bool,
        base_alert_level: AlertLevel,
        disagreement_type: DisagreementType,
        base_alerts: Sequence[ShelfAlert],
        entity_id: str,
    ) -> tuple[AlertLevel, ShelfStatus, tuple[ShelfAlert, ...]]:
        """Apply stock-level alerts and ShelfStatus priority (`STOCK_OUT` never masks `is_conflict`)."""
        alerts = list(base_alerts)
        alert_level: AlertLevel = base_alert_level

        if final_count <= 0:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.STOCK_OUT,
                    severity="CRITICAL",
                    message=f"Stock-out on {entity_id}: final count is 0.",
                    shelf_id=entity_id,
                )
            )
            alert_level = "RED"
        elif final_count <= low_stock_threshold:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.LOW_STOCK,
                    severity="WARNING",
                    message=(
                        f"Low stock on {entity_id}: final count {final_count} "
                        f"<= threshold {low_stock_threshold}."
                    ),
                    shelf_id=entity_id,
                )
            )
            alert_level = _max_alert_level(alert_level, "WARNING")

        if is_conflict:
            shelf_status = ShelfStatus.ALERT
        elif final_count <= 0:
            shelf_status = ShelfStatus.STOCK_OUT
        elif final_count <= low_stock_threshold:
            shelf_status = ShelfStatus.LOW_STOCK
        elif disagreement_type != DisagreementType.AGREEMENT:
            shelf_status = ShelfStatus.ALERT
        else:
            shelf_status = ShelfStatus.NORMAL

        return alert_level, shelf_status, _deduplicate_alerts(alerts)

    def _attribute_shelf_to_slots(
        self,
        *,
        slot_vs: list[SlotVisionInput],
        shelf_kernel: _KernelOutcome,
        shelf_weight: WeightReading,
        shelf_w_est: WeightEstimateResult,
        any_cam_on: bool,
        all_cams_on: bool,
        slot_foreign_counts: Sequence[int] | None = None,
    ) -> list[tuple[SlotVisionInput, _KernelOutcome]]:
        """Deterministically attribute single-loadcell shelf count & conflict to slots."""
        m = len(self.slots)
        total_v = sum(_effective_vision_count(v) for v in slot_vs)
        target_total = max(0, int(shelf_kernel.final_count))
        delta = target_total - total_v
        sen_on = bool(shelf_weight.sensor_online) and _is_finite_weight_reading(shelf_weight)
        partial_cam_offline = any_cam_on and (not all_cams_on)

        slot_counts = [_effective_vision_count(v) for v in slot_vs]
        adjusted_slots: set[str] = set()

        if not any_cam_on:
            prevs = [self._prev_slot_counts.get(s.slot_id) for s in self.slots]
            if all(p is not None for p in prevs) and sum(int(p) for p in prevs if p is not None) == target_total:
                slot_counts = [int(p) for p in prevs if p is not None]
            else:
                q, r = divmod(target_total, m)
                slot_counts = [q + (1 if i < r else 0) for i in range(m)]
                adjusted_slots = {s.slot_id for s in self.slots}
        elif partial_cam_offline and sen_on and (not shelf_w_est.is_settled):
            for idx, (slot, v) in enumerate(zip(self.slots, slot_vs)):
                if not v.camera_online:
                    slot_counts[idx] = self._prev_slot_counts.get(slot.slot_id, 0)
            if sum(slot_counts) != target_total:
                slot_counts = [_effective_vision_count(v) for v in slot_vs]
        elif delta == 0:
            for idx, (slot, v) in enumerate(zip(self.slots, slot_vs)):
                if not v.camera_online:
                    prev = self._prev_slot_counts.get(slot.slot_id, 0)
                    slot_counts[idx] = prev
            # Ensure exact sum preservation if an offline slot had non-zero prev
            diff = target_total - sum(slot_counts)
            if diff != 0:
                slot_counts = [_effective_vision_count(v) for v in slot_vs]
                diff = target_total - sum(slot_counts)
                if diff > 0:
                    slot_counts[0] += diff
        elif delta > 0:
            ranked = sorted(
                range(m),
                key=lambda i: (
                    0 if not slot_vs[i].camera_online else 1,
                    _effective_vision_confidence(slot_vs[i]),
                    -(self.slots[i].capacity - slot_counts[i]),
                    i,
                ),
            )
            remaining = delta
            # First pass up to capacity
            for i in ranked:
                if remaining <= 0:
                    break
                headroom = max(0, self.slots[i].capacity - slot_counts[i])
                add = min(remaining, headroom)
                if add > 0:
                    slot_counts[i] += add
                    remaining -= add
                    adjusted_slots.add(self.slots[i].slot_id)
            # Overflow pass round-robin from rank 0
            pos = 0
            while remaining > 0 and ranked:
                i = ranked[pos % len(ranked)]
                slot_counts[i] += 1
                remaining -= 1
                adjusted_slots.add(self.slots[i].slot_id)
                pos += 1
        else:  # delta < 0
            remaining = -delta
            ranked_pos = sorted(
                [i for i in range(m) if slot_counts[i] > 0],
                key=lambda i: (_effective_vision_confidence(slot_vs[i]), i),
            )
            while remaining > 0 and ranked_pos:
                progressed = False
                for i in ranked_pos:
                    if slot_counts[i] > 0:
                        slot_counts[i] -= 1
                        remaining -= 1
                        adjusted_slots.add(self.slots[i].slot_id)
                        progressed = True
                        if remaining == 0:
                            break
                if not progressed:
                    break

        tau_c = float(self.fusion_config.vision_conf_threshold)
        w_conf = round(float(shelf_w_est.confidence), 4) if sen_on else 0.0
        global_fault = (not sen_on) or (not any_cam_on)
        foreigns_per_slot = (
            list(slot_foreign_counts)
            if slot_foreign_counts is not None
            else [
                max(int(v.foreign_object_count), sum(1 for b in v.boxes if _is_foreign_box(b)))
                for v in slot_vs
            ]
        )

        # If shelf has a conflict but neither global fault, visual foreign object, nor adjusted slot
        # identifies a culprit (e.g., anomalous weight residual with n_v == n_w), mark lowest-conf slot.
        any_local_culprit = any(
            (s.slot_id in adjusted_slots)
            or (not v.camera_online)
            or (foreigns_per_slot[idx] > 0)
            for idx, (s, v) in enumerate(zip(self.slots, slot_vs))
        )
        fallback_conflict_idx: int | None = None
        if shelf_kernel.is_conflict and not global_fault and not any_local_culprit:
            fallback_conflict_idx = min(
                range(m),
                key=lambda i: (_effective_vision_confidence(slot_vs[i]), i),
            )

        outcomes: list[tuple[SlotVisionInput, _KernelOutcome]] = []
        for idx, (slot, v, final_c) in enumerate(zip(self.slots, slot_vs, slot_counts)):
            c_v = _effective_vision_confidence(v)
            slot_foreign = foreigns_per_slot[idx]
            is_slot_culprit = (
                global_fault
                or (slot.slot_id in adjusted_slots)
                or (not v.camera_online)
                or (slot_foreign > 0)
                or (idx == fallback_conflict_idx)
            )
            if is_slot_culprit and shelf_kernel.is_conflict:
                slot_reasons = list(shelf_kernel.conflict_reasons)
                if not v.camera_online and "CAMERA_OFFLINE" not in slot_reasons:
                    slot_reasons.insert(0, "CAMERA_OFFLINE")
                if slot_foreign > 0 and "FOREIGN_OBJECT" not in slot_reasons:
                    slot_reasons.append("FOREIGN_OBJECT")
                if not slot_reasons:
                    slot_reasons.append(shelf_kernel.disagreement_type.value)
                slot_alerts = tuple(
                    ShelfAlert(
                        alert_type=a.alert_type,
                        severity=a.severity,
                        message=a.message,
                        shelf_id=slot.slot_id,
                    )
                    for a in shelf_kernel.alerts
                    if not (
                        a.alert_type == AlertType.SENSOR_OFFLINE
                        and v.camera_online
                        and sen_on
                    )
                )
                eff_v_cnt = _effective_vision_count(v)
                slot_d_score = (
                    1.0
                    if (not v.camera_online or not sen_on)
                    else round(
                        float(abs(final_c - eff_v_cnt))
                        if slot.slot_id in adjusted_slots
                        else shelf_kernel.disagreement_score,
                        3,
                    )
                )
                outcome = _KernelOutcome(
                    disagreement_type=shelf_kernel.disagreement_type,
                    final_count=int(final_c),
                    weight_count=None,
                    disagreement_score=slot_d_score,
                    vision_confidence=round(c_v, 4),
                    weight_confidence=w_conf,
                    fused_confidence=shelf_kernel.fused_confidence,
                    is_conflict=True,
                    alert_level=shelf_kernel.alert_level,
                    conflict_reasons=tuple(dict.fromkeys(slot_reasons)),
                    alerts=slot_alerts,
                    explanation=(
                        f"Slot {slot.slot_id} attributed from shelf-level "
                        f"{shelf_kernel.disagreement_type.value}: vision={eff_v_cnt}, final={final_c}."
                    ),
                )
            elif is_slot_culprit and not v.camera_online:
                # Defensive: offline camera in one slot when other slots are online
                outcome = _KernelOutcome(
                    disagreement_type=DisagreementType.LOW_CONFIDENCE_VISION,
                    final_count=int(final_c),
                    weight_count=None,
                    disagreement_score=1.0,
                    vision_confidence=0.0,
                    weight_confidence=w_conf,
                    fused_confidence=round(w_conf * 0.5, 4),
                    is_conflict=True,
                    alert_level="RED",
                    conflict_reasons=("CAMERA_OFFLINE",),
                    alerts=(
                        ShelfAlert(
                            alert_type=AlertType.SENSOR_OFFLINE,
                            severity="CRITICAL",
                            message=f"Camera offline for {slot.slot_id}; attributed count={final_c}.",
                            shelf_id=slot.slot_id,
                        ),
                    ),
                    explanation=f"Camera offline on {slot.slot_id}; attributed count={final_c}.",
                )
            elif sen_on and not shelf_weight.is_settled:
                outcome = _KernelOutcome(
                    disagreement_type=DisagreementType.WEIGHT_UNSTABLE,
                    final_count=int(final_c),
                    weight_count=None,
                    disagreement_score=0.0,
                    vision_confidence=round(c_v, 4),
                    weight_confidence=w_conf,
                    fused_confidence=round(0.8 * c_v + 0.2 * w_conf, 4),
                    is_conflict=False,
                    alert_level="WARNING",
                    conflict_reasons=(),
                    alerts=(
                        ShelfAlert(
                            alert_type=AlertType.WEIGHT_ANOMALY,
                            severity="WARNING",
                            message=f"Shelf loadcell unsettled; holding vision count={final_c} on {slot.slot_id}.",
                            shelf_id=slot.slot_id,
                        ),
                    ),
                    explanation=f"Shelf loadcell unsettled; slot {slot.slot_id} holds vision count={final_c}.",
                )
            elif v.camera_online and _effective_vision_count(v) > 0 and c_v < tau_c:
                outcome = _KernelOutcome(
                    disagreement_type=DisagreementType.LOW_CONFIDENCE_VISION,
                    final_count=int(final_c),
                    weight_count=None,
                    disagreement_score=0.0,
                    vision_confidence=round(c_v, 4),
                    weight_confidence=w_conf,
                    fused_confidence=round(max(c_v, w_conf) * 0.85, 4),
                    is_conflict=False,
                    alert_level="WARNING",
                    conflict_reasons=(),
                    alerts=(),
                    explanation=f"Low-confidence vision on {slot.slot_id} (C_v={c_v:.2f}) corroborated by shelf weight.",
                )
            else:
                outcome = _KernelOutcome(
                    disagreement_type=DisagreementType.AGREEMENT,
                    final_count=int(final_c),
                    weight_count=None,
                    disagreement_score=0.0,
                    vision_confidence=round(c_v, 4),
                    weight_confidence=w_conf,
                    fused_confidence=round(min(1.0, 1.0 - (1.0 - c_v) * (1.0 - w_conf)), 4),
                    is_conflict=False,
                    alert_level="NONE",
                    conflict_reasons=(),
                    alerts=(),
                    explanation=f"Slot {slot.slot_id} agrees with shelf loadcell (count={final_c}).",
                )

            outcomes.append((v, outcome))

        return outcomes

    def fuse_frame(
        self,
        slot_inputs: Sequence[SlotVisionInput] | dict[str, SlotVisionInput] | FrameSlotAnalysisLike,
        shelf_weight: WeightReading | None = None,
        slot_weights: dict[str, WeightReading] | None = None,
        re_infer_fn: Callable[[], Any] | None = None,
        scenario_name: str | None = None,
    ) -> ShelfFusionSnapshot:
        """Fuse per-slot vision inputs with per-slot or shelf-aggregate weight readings."""
        if slot_weights:
            for sid in slot_weights:
                if sid not in self._slot_map:
                    raise ValueError(f"Unknown slot_id {sid!r} in slot_weights.")

        slot_v_map, image_path, frame_size, frame_foreign_total, input_ts = self._normalize_slot_inputs(
            slot_inputs
        )
        per_slot_mode = bool(slot_weights is not None and len(slot_weights) > 0)
        shelf_mode = (not per_slot_mode) and (shelf_weight is not None)

        # Tier-2 verification check
        verification_triggered = False
        if self.fusion_config.enable_tier2_verification:
            tau_d = float(self.fusion_config.disagreement_threshold)
            tau_c = float(self.fusion_config.vision_conf_threshold)

            if per_slot_mode and slot_weights is not None:
                for slot in self.slots:
                    v = slot_v_map[slot.slot_id]
                    eff_v = _effective_vision_count(v)
                    c_v = _effective_vision_confidence(v)
                    if v.camera_online and eff_v > 0 and c_v < tau_c:
                        verification_triggered = True
                        break
                    w = slot_weights.get(slot.slot_id)
                    if w is not None and w.sensor_online and _is_finite_weight_reading(w):
                        w_est = self._slot_estimators[slot.slot_id].estimate(w)
                        if abs(eff_v - w_est.estimated_count) > tau_d:
                            verification_triggered = True
                            break
            elif shelf_mode and shelf_weight is not None:
                total_v_pre = sum(_effective_vision_count(slot_v_map[s.slot_id]) for s in self.slots)
                if shelf_weight.sensor_online and _is_finite_weight_reading(shelf_weight):
                    shelf_w_pre = self._shelf_estimator.estimate(shelf_weight)
                    if abs(total_v_pre - shelf_w_pre.estimated_count) > tau_d:
                        verification_triggered = True
                if not verification_triggered:
                    for slot in self.slots:
                        v = slot_v_map[slot.slot_id]
                        if (
                            v.camera_online
                            and _effective_vision_count(v) > 0
                            and _effective_vision_confidence(v) < tau_c
                        ):
                            verification_triggered = True
                            break
            else:
                for slot in self.slots:
                    v = slot_v_map[slot.slot_id]
                    if (
                        v.camera_online
                        and _effective_vision_count(v) > 0
                        and _effective_vision_confidence(v) < tau_c
                    ):
                        verification_triggered = True
                        break

        if verification_triggered and re_infer_fn is not None:
            t2 = re_infer_fn()
            if t2 is not None:
                if isinstance(t2, VisionEstimate):
                    if t2.image_path is not None:
                        image_path = t2.image_path
                    frame_foreign_total = (
                        0 if not bool(t2.camera_online) else max(0, int(t2.foreign_object_count))
                    )
                    if t2.boxes:
                        if frame_size is not None:
                            fw, fh = frame_size
                        else:
                            fw, fh = self._infer_frame_size_from_rois()
                            finite_t2_boxes = [
                                cb
                                for cb in (_coerce_box(b) for b in t2.boxes)
                                if _is_finite_box(cb)
                            ]
                            if finite_t2_boxes:
                                fw = max(
                                    fw,
                                    int(
                                        max(max(float(b.x1), float(b.x2)) for b in finite_t2_boxes)
                                        + 1.0
                                    ),
                                )
                                fh = max(
                                    fh,
                                    int(
                                        max(max(float(b.y1), float(b.y2)) for b in finite_t2_boxes)
                                        + 1.0
                                    ),
                                )
                        slot_v_map = self.assign_boxes_to_slots(t2, fw, fh)
                    elif len(self.slots) == 1:
                        sid = self.slots[0].slot_id
                        slot_v_map = {sid: SlotVisionInput.from_vision_estimate(sid, t2)}
                    else:
                        slot_v_map = self._reconcile_boxless_tier2(t2, slot_v_map)
                else:
                    t2_map, t2_img, t2_fsize, t2_foreign, t2_ts = self._normalize_slot_inputs(
                        t2, default_tier=2
                    )
                    slot_v_map = t2_map
                    if t2_img is not None:
                        image_path = t2_img
                    if t2_fsize is not None:
                        frame_size = t2_fsize
                    frame_foreign_total = t2_foreign
                    if t2_ts is not None:
                        input_ts = t2_ts

        slot_vs = [_normalize_slot_vision_input(slot_v_map[s.slot_id]) for s in self.slots]
        slot_foreign_counts = [
            max(int(v.foreign_object_count), sum(1 for b in v.boxes if _is_foreign_box(b)))
            for v in slot_vs
        ]
        residual_frame_foreign = max(0, int(frame_foreign_total) - sum(slot_foreign_counts))
        if residual_frame_foreign > 0 and slot_vs:
            ranked_foreign = sorted(
                range(len(self.slots)),
                key=lambda idx: (_effective_vision_confidence(slot_vs[idx]), idx),
            )
            for k in range(residual_frame_foreign):
                slot_foreign_counts[ranked_foreign[k % len(ranked_foreign)]] += 1

        slot_outcomes: list[_KernelOutcome] = []

        if per_slot_mode and slot_weights is not None:
            slot_w_ests: dict[str, WeightEstimateResult] = {}
            for idx, (slot, v) in enumerate(zip(self.slots, slot_vs)):
                w_reading = slot_weights.get(slot.slot_id)
                prev_c = self._prev_slot_counts.get(slot.slot_id)
                if w_reading is not None:
                    w_finite = _is_finite_weight_reading(w_reading)
                    safe_w_reading = (
                        w_reading
                        if w_finite
                        else WeightReading(
                            shelf_id=w_reading.shelf_id,
                            raw_grams=0.0,
                            filtered_grams=0.0,
                            std_grams=0.0,
                            is_settled=False,
                            sensor_online=False,
                            timestamp=w_reading.timestamp,
                        )
                    )
                    w_est = self._slot_estimators[slot.slot_id].estimate(safe_w_reading)
                    slot_w_ests[slot.slot_id] = w_est
                    outcome = self._run_core_kernel(
                        vision_count=_effective_vision_count(v),
                        vision_conf=_effective_vision_confidence(v),
                        foreign_count=slot_foreign_counts[idx],
                        camera_online=v.camera_online,
                        weight_reading=w_reading,
                        weight_est=w_est,
                        prev_count=prev_c,
                        entity_id=slot.slot_id,
                    )
                else:
                    outcome = self._run_missing_weight_kernel(
                        slot_v=v,
                        prev_count=prev_c,
                        foreign_count_override=slot_foreign_counts[idx],
                    )
                slot_outcomes.append(outcome)

            total_vision_count = sum(_effective_vision_count(v) for v in slot_vs)
            total_weight_count = sum(
                int(o.weight_count) for o in slot_outcomes if o.weight_count is not None
            )
            online_w_ests = [
                slot_w_ests[sid]
                for sid, w in slot_weights.items()
                if sid in slot_w_ests and w.sensor_online and _is_finite_weight_reading(w)
            ]
            weight_grams = round(sum(float(e.net_grams) for e in slot_w_ests.values()), 2)
            residual_ratio = round(max((float(e.residual_ratio) for e in online_w_ests), default=0.0), 4)
            is_settled = bool(online_w_ests) and all(
                bool(w.is_settled)
                for w in slot_weights.values()
                if w.sensor_online and _is_finite_weight_reading(w)
            )
            shelf_w_conf = round(
                float(np.mean([e.confidence for e in online_w_ests])) if online_w_ests else 0.0,
                4,
            )
            shelf_kernel: _KernelOutcome | None = None

        elif shelf_mode and shelf_weight is not None:
            shelf_w_finite = _is_finite_weight_reading(shelf_weight)
            safe_shelf_w = (
                shelf_weight
                if shelf_w_finite
                else WeightReading(
                    shelf_id=shelf_weight.shelf_id,
                    raw_grams=0.0,
                    filtered_grams=0.0,
                    std_grams=0.0,
                    is_settled=False,
                    sensor_online=False,
                    timestamp=shelf_weight.timestamp,
                )
            )
            shelf_w_est = self._shelf_estimator.estimate(safe_shelf_w)
            shelf_sen_on = bool(shelf_weight.sensor_online) and shelf_w_finite
            any_cam_on = any(v.camera_online for v in slot_vs)
            all_cams_on = all(v.camera_online for v in slot_vs)
            partial_cam_offline = any_cam_on and (not all_cams_on)
            total_v = sum(_effective_vision_count(v) for v in slot_vs)
            online_vs = [v for v in slot_vs if v.camera_online]
            if not any_cam_on:
                shelf_c_v = 0.0
            else:
                online_prod = sum(_effective_vision_count(v) for v in online_vs)
                if online_prod > 0:
                    shelf_c_v = sum(
                        _effective_vision_count(v) * _effective_vision_confidence(v)
                        for v in online_vs
                    ) / float(online_prod)
                else:
                    shelf_c_v = 0.90

            total_foreign = sum(slot_foreign_counts)
            prev_shelf = self._prev_shelf_counts.get(self.shelf_id)

            if partial_cam_offline:
                offline_ids = [s.slot_id for s, v in zip(self.slots, slot_vs) if not v.camera_online]
                partial_cam_alert = ShelfAlert(
                    alert_type=AlertType.SENSOR_OFFLINE,
                    severity="CRITICAL",
                    message=(
                        f"Partial camera offline on {self.shelf_id} "
                        f"(offline slot(s): {', '.join(offline_ids)})."
                    ),
                    shelf_id=self.shelf_id,
                )
                if not shelf_sen_on:
                    base_kernel = self._run_core_kernel(
                        vision_count=total_v,
                        vision_conf=shelf_c_v,
                        foreign_count=total_foreign,
                        camera_online=True,
                        weight_reading=shelf_weight,
                        weight_est=shelf_w_est,
                        prev_count=prev_shelf,
                        entity_id=self.shelf_id,
                    )
                    shelf_kernel = _KernelOutcome(
                        disagreement_type=base_kernel.disagreement_type,
                        final_count=base_kernel.final_count,
                        weight_count=base_kernel.weight_count,
                        disagreement_score=base_kernel.disagreement_score,
                        vision_confidence=base_kernel.vision_confidence,
                        weight_confidence=base_kernel.weight_confidence,
                        fused_confidence=base_kernel.fused_confidence,
                        is_conflict=True,
                        alert_level="RED",
                        conflict_reasons=tuple(
                            dict.fromkeys(["PARTIAL_CAMERA_OFFLINE", *base_kernel.conflict_reasons])
                        ),
                        alerts=_deduplicate_alerts([partial_cam_alert, *base_kernel.alerts]),
                        explanation=(
                            f"Partial camera offline ({', '.join(offline_ids)}) and weight sensor "
                            f"{'invalid/non-finite' if not shelf_w_finite else 'offline'} on "
                            f"{self.shelf_id}; using online vision ({base_kernel.final_count})."
                        ),
                    )
                elif not shelf_w_est.is_settled:
                    offline_prev_sum = sum(
                        self._prev_slot_counts.get(s.slot_id, 0)
                        for s, v in zip(self.slots, slot_vs)
                        if not v.camera_online
                    )
                    hold_total = total_v + offline_prev_sum
                    n_w = int(shelf_w_est.estimated_count)
                    c_w = float(shelf_w_est.confidence)
                    reasons_p: list[str] = ["PARTIAL_CAMERA_OFFLINE", "WEIGHT_UNSTABLE"]
                    alerts_p: list[ShelfAlert] = [
                        partial_cam_alert,
                        ShelfAlert(
                            alert_type=AlertType.WEIGHT_ANOMALY,
                            severity="WARNING",
                            message=(
                                f"Loadcell unsettled on {self.shelf_id} (std={shelf_weight.std_grams:.1f}g) "
                                f"while camera offline in {', '.join(offline_ids)}."
                            ),
                            shelf_id=self.shelf_id,
                        ),
                    ]
                    if total_foreign > 0:
                        reasons_p.append("FOREIGN_OBJECT")
                        alerts_p.append(
                            ShelfAlert(
                                alert_type=AlertType.FOREIGN_OBJECT,
                                severity="WARNING",
                                message=f"Foreign object ({total_foreign}) detected on {self.shelf_id}.",
                                shelf_id=self.shelf_id,
                            )
                        )
                    if shelf_w_est.is_anomalous_multiple:
                        reasons_p.append("ANOMALOUS_WEIGHT_RESIDUAL")
                    shelf_kernel = _KernelOutcome(
                        disagreement_type=DisagreementType.WEIGHT_UNSTABLE,
                        final_count=int(hold_total),
                        weight_count=n_w,
                        disagreement_score=max(1.0, round(float(abs(n_w - total_v)), 3)),
                        vision_confidence=round(shelf_c_v, 4),
                        weight_confidence=round(c_w, 4),
                        fused_confidence=round(min(1.0, 0.5 * shelf_c_v + 0.2 * c_w), 4),
                        is_conflict=True,
                        alert_level="RED",
                        conflict_reasons=tuple(reasons_p),
                        alerts=_deduplicate_alerts(alerts_p),
                        explanation=(
                            f"Partial camera offline ({', '.join(offline_ids)}) with unsettled weight "
                            f"on {self.shelf_id}; holding count={hold_total}."
                        ),
                    )
                elif int(shelf_w_est.estimated_count) >= total_v:
                    n_w = int(shelf_w_est.estimated_count)
                    c_w = float(shelf_w_est.confidence)
                    has_anom_or_foreign = (total_foreign > 0) or shelf_w_est.is_anomalous_multiple
                    dtype_p = (
                        DisagreementType.FOREIGN_OBJECT_OR_LEANING
                        if has_anom_or_foreign
                        else DisagreementType.LOW_CONFIDENCE_VISION
                    )
                    reasons_p = ["PARTIAL_CAMERA_OFFLINE"]
                    alerts_p = [partial_cam_alert]
                    if total_foreign > 0:
                        reasons_p.append("FOREIGN_OBJECT")
                        alerts_p.append(
                            ShelfAlert(
                                alert_type=AlertType.FOREIGN_OBJECT,
                                severity="WARNING",
                                message=f"Foreign object ({total_foreign}) detected on {self.shelf_id}.",
                                shelf_id=self.shelf_id,
                            )
                        )
                    if shelf_w_est.is_anomalous_multiple:
                        reasons_p.append("ANOMALOUS_WEIGHT_RESIDUAL")
                    if has_anom_or_foreign:
                        alerts_p.append(
                            ShelfAlert(
                                alert_type=AlertType.DISAGREEMENT_ALERT,
                                severity="CRITICAL",
                                message=(
                                    f"Foreign object or leaning load conflict on {self.shelf_id} "
                                    f"with partial camera offline: Vision={total_v}, "
                                    f"Weight={shelf_w_est.net_grams:.0f}g (r_w={shelf_w_est.residual_ratio:.2f})."
                                ),
                                shelf_id=self.shelf_id,
                            )
                        )
                    shelf_kernel = _KernelOutcome(
                        disagreement_type=dtype_p,
                        final_count=n_w,
                        weight_count=n_w,
                        disagreement_score=max(1.0, round(float(abs(n_w - total_v)), 3)),
                        vision_confidence=round(shelf_c_v, 4),
                        weight_confidence=round(c_w, 4),
                        fused_confidence=round(
                            min(1.0, 0.65 * c_w + 0.35 * shelf_c_v * (len(online_vs) / len(slot_vs))),
                            4,
                        ),
                        is_conflict=True,
                        alert_level="RED",
                        conflict_reasons=tuple(reasons_p),
                        alerts=_deduplicate_alerts(alerts_p),
                        explanation=(
                            f"Partial camera offline ({', '.join(offline_ids)}) on {self.shelf_id}; "
                            f"settled weight ({n_w}) accounts for shelf total over online vision ({total_v})."
                        ),
                    )
                else:
                    base_kernel = self._run_core_kernel(
                        vision_count=total_v,
                        vision_conf=shelf_c_v,
                        foreign_count=total_foreign,
                        camera_online=True,
                        weight_reading=shelf_weight,
                        weight_est=shelf_w_est,
                        prev_count=prev_shelf,
                        entity_id=self.shelf_id,
                    )
                    dtype_p = (
                        DisagreementType.LOW_CONFIDENCE_VISION
                        if base_kernel.disagreement_type == DisagreementType.AGREEMENT
                        else base_kernel.disagreement_type
                    )
                    shelf_kernel = _KernelOutcome(
                        disagreement_type=dtype_p,
                        final_count=base_kernel.final_count,
                        weight_count=base_kernel.weight_count,
                        disagreement_score=max(1.0, float(base_kernel.disagreement_score)),
                        vision_confidence=base_kernel.vision_confidence,
                        weight_confidence=base_kernel.weight_confidence,
                        fused_confidence=base_kernel.fused_confidence,
                        is_conflict=True,
                        alert_level="RED",
                        conflict_reasons=tuple(
                            dict.fromkeys(["PARTIAL_CAMERA_OFFLINE", *base_kernel.conflict_reasons])
                        ),
                        alerts=_deduplicate_alerts([partial_cam_alert, *base_kernel.alerts]),
                        explanation=(
                            f"Partial camera offline ({', '.join(offline_ids)}); {base_kernel.explanation}"
                        ),
                    )
            else:
                shelf_kernel = self._run_core_kernel(
                    vision_count=total_v,
                    vision_conf=shelf_c_v,
                    foreign_count=total_foreign,
                    camera_online=any_cam_on,
                    weight_reading=shelf_weight,
                    weight_est=shelf_w_est,
                    prev_count=prev_shelf,
                    entity_id=self.shelf_id,
                )

            attributed = self._attribute_shelf_to_slots(
                slot_vs=slot_vs,
                shelf_kernel=shelf_kernel,
                shelf_weight=shelf_weight,
                shelf_w_est=shelf_w_est,
                any_cam_on=any_cam_on,
                all_cams_on=all_cams_on,
                slot_foreign_counts=slot_foreign_counts,
            )
            slot_outcomes = [pair[1] for pair in attributed]

            total_vision_count = total_v
            total_weight_count = int(shelf_w_est.estimated_count) if shelf_sen_on else 0
            weight_grams = round(float(shelf_w_est.net_grams), 2)
            residual_ratio = round(float(shelf_w_est.residual_ratio), 4)
            is_settled = bool(shelf_sen_on and shelf_weight.is_settled)
            shelf_w_conf = round(float(shelf_w_est.confidence) if shelf_sen_on else 0.0, 4)

        else:
            # Missing-weight fallback mode
            for idx, (slot, v) in enumerate(zip(self.slots, slot_vs)):
                prev_c = self._prev_slot_counts.get(slot.slot_id)
                slot_outcomes.append(
                    self._run_missing_weight_kernel(
                        slot_v=v,
                        prev_count=prev_c,
                        foreign_count_override=slot_foreign_counts[idx],
                    )
                )
            total_vision_count = sum(_effective_vision_count(v) for v in slot_vs)
            total_weight_count = 0
            weight_grams = 0.0
            residual_ratio = 0.0
            is_settled = False
            shelf_w_conf = 0.0
            shelf_kernel = None

        # Derive per-slot inventory events via fusion.metrics.derive_inventory_events
        slot_ids = [s.slot_id for s in self.slots]
        slot_final_counts = [int(o.final_count) for o in slot_outcomes]
        slot_prev_counts = [
            self._prev_slot_counts.get(sid, curr)
            for sid, curr in zip(slot_ids, slot_final_counts)
        ]
        slot_events = derive_inventory_events(slot_prev_counts, slot_final_counts, delta_threshold=0)
        slot_deltas = [int(curr - prev) for prev, curr in zip(slot_prev_counts, slot_final_counts)]
        for sid, curr in zip(slot_ids, slot_final_counts):
            self._prev_slot_counts[sid] = int(curr)

        slot_results: list[SlotFusionResult] = []
        for slot, v, outcome, ev, delta in zip(
            self.slots, slot_vs, slot_outcomes, slot_events, slot_deltas
        ):
            slot_alert_level, slot_status, slot_alerts = self._apply_stock_and_status(
                final_count=int(outcome.final_count),
                low_stock_threshold=int(slot.low_stock_threshold),
                is_conflict=bool(outcome.is_conflict),
                base_alert_level=outcome.alert_level,
                disagreement_type=outcome.disagreement_type,
                base_alerts=outcome.alerts,
                entity_id=slot.slot_id,
            )
            slot_results.append(
                SlotFusionResult(
                    slot_id=slot.slot_id,
                    vision_count=_effective_vision_count(v),
                    weight_count=int(outcome.weight_count) if outcome.weight_count is not None else None,
                    final_count=int(outcome.final_count),
                    vision_confidence=float(outcome.vision_confidence),
                    weight_confidence=float(outcome.weight_confidence),
                    fused_confidence=float(outcome.fused_confidence),
                    disagreement_score=float(outcome.disagreement_score),
                    disagreement_type=outcome.disagreement_type,
                    is_conflict=bool(outcome.is_conflict),
                    alert_level=slot_alert_level,
                    conflict_reasons=outcome.conflict_reasons,
                    shelf_status=slot_status,
                    event_type=str(ev),
                    delta_count=int(delta),
                    alerts=slot_alerts,
                    explanation=str(outcome.explanation),
                )
            )

        # Shelf-level aggregation
        total_final_count = int(sum(r.final_count for r in slot_results))
        prev_shelf_count = self._prev_shelf_counts.get(self.shelf_id, total_final_count)
        shelf_event_type = derive_inventory_events(
            [prev_shelf_count], [total_final_count], delta_threshold=0
        )[0]
        shelf_delta_count = int(total_final_count - prev_shelf_count)
        self._prev_shelf_counts[self.shelf_id] = total_final_count

        if shelf_kernel is not None:
            has_conflict = bool(shelf_kernel.is_conflict or any(r.is_conflict for r in slot_results))
            shelf_disagreement_type = shelf_kernel.disagreement_type
            if has_conflict and shelf_disagreement_type == DisagreementType.AGREEMENT:
                conflicting_types = [r.disagreement_type for r in slot_results if r.is_conflict]
                if conflicting_types:
                    shelf_disagreement_type = max(
                        conflicting_types,
                        key=lambda dt: _DISAGREEMENT_PRIORITY[dt],
                    )
            shelf_disagreement_score = float(shelf_kernel.disagreement_score)
            shelf_v_conf = float(shelf_kernel.vision_confidence)
            base_shelf_alert_level = _max_alert_level(
                shelf_kernel.alert_level, *(o.alert_level for o in slot_outcomes)
            )
            slot_non_stock_alerts = [
                ShelfAlert(
                    alert_type=a.alert_type,
                    severity=a.severity,
                    message=a.message,
                    shelf_id=self.shelf_id,
                )
                for r in slot_results
                if r.is_conflict
                for a in r.alerts
                if a.alert_type not in (AlertType.LOW_STOCK, AlertType.STOCK_OUT)
            ]
            base_shelf_alerts: list[ShelfAlert] = list(
                _deduplicate_alerts([*shelf_kernel.alerts, *slot_non_stock_alerts])
            )
            shelf_explanation = shelf_kernel.explanation
        else:
            has_conflict = any(r.is_conflict for r in slot_results)
            shelf_disagreement_type = max(
                (r.disagreement_type for r in slot_results),
                key=lambda dt: _DISAGREEMENT_PRIORITY[dt],
                default=DisagreementType.AGREEMENT,
            )
            if per_slot_mode and slot_weights is not None:
                weighted_pairs = [
                    (v, o)
                    for slot, v, o in zip(self.slots, slot_vs, slot_outcomes)
                    if slot.slot_id in slot_weights
                ]
                weighted_online_pairs = [
                    (v, o) for v, o in weighted_pairs if o.weight_count is not None
                ]
                offline_scores = [
                    o.disagreement_score
                    for slot, v, o in zip(self.slots, slot_vs, slot_outcomes)
                    if (not v.camera_online) or (slot.slot_id in slot_weights and o.weight_count is None)
                ]
                if weighted_online_pairs:
                    w_v_sum = sum(_effective_vision_count(v) for v, _ in weighted_online_pairs)
                    w_w_sum = sum(
                        int(o.weight_count)
                        for _, o in weighted_online_pairs
                        if o.weight_count is not None
                    )
                    max_w_slot_d = max(float(o.disagreement_score) for _, o in weighted_online_pairs)
                    shelf_disagreement_score = round(
                        max(
                            float(abs(w_v_sum - w_w_sum)),
                            max_w_slot_d,
                            max(offline_scores, default=0.0),
                        ),
                        3,
                    )
                else:
                    shelf_disagreement_score = round(
                        max((r.disagreement_score for r in slot_results), default=0.0), 3
                    )
            else:
                shelf_disagreement_score = round(
                    max((r.disagreement_score for r in slot_results), default=0.0), 3
                )
            online_vs = [v for v in slot_vs if v.camera_online]
            if not online_vs:
                shelf_v_conf = 0.0
            else:
                online_prod = sum(_effective_vision_count(v) for v in online_vs)
                if online_prod > 0:
                    shelf_v_conf = round(
                        sum(
                            _effective_vision_count(v) * _effective_vision_confidence(v)
                            for v in online_vs
                        )
                        / float(online_prod),
                        4,
                    )
                else:
                    shelf_v_conf = 0.90
            base_shelf_alert_level = _max_alert_level(*(o.alert_level for o in slot_outcomes))
            base_shelf_alerts = [
                alert
                for r in slot_results
                for alert in r.alerts
                if alert.alert_type not in (AlertType.LOW_STOCK, AlertType.STOCK_OUT)
            ]
            conflict_slots = [r.slot_id for r in slot_results if r.is_conflict]
            if conflict_slots:
                shelf_explanation = (
                    f"Shelf {self.shelf_id}: conflict detected in slot(s) {', '.join(conflict_slots)}; "
                    f"total_vision={total_vision_count}, total_weight={total_weight_count}, "
                    f"total_final={total_final_count}."
                )
            else:
                shelf_explanation = (
                    f"Shelf {self.shelf_id}: total_vision={total_vision_count}, "
                    f"total_weight={total_weight_count}, total_final={total_final_count}."
                )

        shelf_alert_level, shelf_status, shelf_alerts = self._apply_stock_and_status(
            final_count=total_final_count,
            low_stock_threshold=int(self.fusion_config.low_stock_threshold),
            is_conflict=has_conflict,
            base_alert_level=base_shelf_alert_level,
            disagreement_type=shelf_disagreement_type,
            base_alerts=base_shelf_alerts,
            entity_id=self.shelf_id,
        )

        ts = (
            str(shelf_weight.timestamp)
            if shelf_weight is not None and shelf_weight.timestamp
            else (input_ts or utc_now_iso())
        )
        active_tier = max((int(v.tier) for v in slot_vs), default=1)

        shelf_decision = FusionDecision(
            shelf_id=self.shelf_id,
            vision_count=int(total_vision_count),
            weight_count=int(total_weight_count),
            final_count=int(total_final_count),
            disagreement_score=float(shelf_disagreement_score),
            vision_confidence=float(shelf_v_conf),
            weight_confidence=float(shelf_w_conf),
            weight_grams=float(weight_grams),
            residual_ratio=float(residual_ratio),
            disagreement_type=shelf_disagreement_type,
            verification_triggered=bool(verification_triggered),
            active_tier=int(active_tier),
            shelf_status=shelf_status,
            event_type=str(shelf_event_type),
            delta_count=int(shelf_delta_count),
            alerts=shelf_alerts,
            explanation=str(shelf_explanation),
            image_path=image_path,
            scenario_name=scenario_name,
            timestamp=ts,
        )

        return ShelfFusionSnapshot(
            shelf_id=self.shelf_id,
            timestamp=ts,
            total_vision_count=int(total_vision_count),
            total_weight_count=int(total_weight_count),
            total_final_count=int(total_final_count),
            weight_grams=float(weight_grams),
            residual_ratio=float(residual_ratio),
            is_settled=bool(is_settled),
            has_conflict=bool(has_conflict),
            alert_level=shelf_alert_level,
            shelf_status=shelf_status,
            disagreement_type=shelf_disagreement_type,
            verification_triggered=bool(verification_triggered),
            slot_results=tuple(slot_results),
            alerts=shelf_alerts,
            shelf_decision=shelf_decision,
            explanation=str(shelf_explanation),
        )

    def evaluate_fusion_sequence(
        self,
        snapshots: Sequence[ShelfFusionSnapshot],
        gt_counts: Sequence[int],
        gt_conflicts: Sequence[bool] | None = None,
        gt_events: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a sequence of `ShelfFusionSnapshot`s using `fusion.metrics`."""
        if len(snapshots) != len(gt_counts):
            raise ValueError(
                f"Length mismatch between snapshots ({len(snapshots)}) and gt_counts ({len(gt_counts)})."
            )
        if gt_conflicts is not None and len(gt_conflicts) != len(snapshots):
            raise ValueError(
                f"Length mismatch between snapshots ({len(snapshots)}) and gt_conflicts ({len(gt_conflicts)})."
            )
        if gt_events is not None and len(gt_events) != len(snapshots):
            raise ValueError(
                f"Length mismatch between snapshots ({len(snapshots)}) and gt_events ({len(gt_events)})."
            )

        if len(snapshots) == 0:
            empty_counting: dict[str, float | int] = {
                "mae": 0.0,
                "rmse": 0.0,
                "exact_accuracy": 0.0,
                "undercount_rate": 0.0,
                "overcount_rate": 0.0,
                "total_samples": 0,
                "exact_matches": 0,
                "undercounts": 0,
                "overcounts": 0,
            }
            return {
                "total_samples": 0,
                "fused": dict(empty_counting),
                "vision": dict(empty_counting),
                "weight": dict(empty_counting),
                "mae_improvement_vs_vision": 0.0,
                "mae_improvement_vs_weight": 0.0,
                "conflict_metrics": None,
                "event_metrics": None,
                "predicted_counts": [],
                "predicted_conflicts": [],
                "predicted_events": [],
            }

        fused_counts = [int(s.total_final_count) for s in snapshots]
        vision_counts = [int(s.total_vision_count) for s in snapshots]
        weight_counts = [int(s.total_weight_count) for s in snapshots]
        pred_conflicts = [bool(s.has_conflict) for s in snapshots]
        pred_events = [str(s.shelf_decision.event_type) for s in snapshots]

        fused_res = evaluate_counting(gt_counts, fused_counts, as_percentage=False)
        vision_res = evaluate_counting(gt_counts, vision_counts, as_percentage=False)
        weight_res = evaluate_counting(gt_counts, weight_counts, as_percentage=False)

        conflict_res: dict[str, Any] | None = None
        if gt_conflicts is not None:
            gt_c = [bool(c) for c in gt_conflicts]
            conflict_res = event_precision_recall_f1(
                gt_c,
                pred_conflicts,
                average="binary",
                positive_label=True,
                zero_division=0.0,
            )

        event_res: dict[str, Any] | None = None
        if gt_events is not None:
            gt_e = [str(e).strip().upper() for e in gt_events]
            event_res = event_precision_recall_f1(
                gt_e,
                pred_events,
                average="macro",
                labels=["TAKE", "RESTOCK", "IDLE"],
                zero_division=0.0,
            )

        return {
            "total_samples": len(snapshots),
            "fused": fused_res,
            "vision": vision_res,
            "weight": weight_res,
            "mae_improvement_vs_vision": float(vision_res["mae"] - fused_res["mae"]),
            "mae_improvement_vs_weight": float(weight_res["mae"] - fused_res["mae"]),
            "conflict_metrics": conflict_res,
            "event_metrics": event_res,
            "predicted_counts": fused_counts,
            "predicted_conflicts": pred_conflicts,
            "predicted_events": pred_events,
        }
