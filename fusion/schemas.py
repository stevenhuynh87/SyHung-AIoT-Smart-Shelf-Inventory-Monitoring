"""Data schemas and enumerations for Disagreement-Aware Vision and Weight Sensor Fusion.

This module defines immutable/structured dataclasses shared across:
- Firmware MQTT payloads (`WeightReading`)
- Two-tier YOLO vision detector (`VisionEstimate`, `DetectionBox`)
- Disagreement-aware fusion engine (`FusionDecision`, `DisagreementType`, `ShelfStatus`, `AlertType`)
- Real-time monitoring dashboard (`ShelfAlert`, `InventoryStateSnapshot`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class DisagreementType(str, Enum):
    """Taxonomy of vision-vs-weight disagreement states on the smart shelf."""

    AGREEMENT = "AGREEMENT"
    VISION_OCCLUSION_SUSPECTED = "VISION_OCCLUSION_SUSPECTED"
    FOREIGN_OBJECT_OR_LEANING = "FOREIGN_OBJECT_OR_LEANING"
    VISION_OVERCOUNT_OR_LIGHT_SWAP = "VISION_OVERCOUNT_OR_LIGHT_SWAP"
    WEIGHT_UNSTABLE = "WEIGHT_UNSTABLE"
    LOW_CONFIDENCE_VISION = "LOW_CONFIDENCE_VISION"


class ShelfStatus(str, Enum):
    """High-level shelf operational status for dashboard display."""

    NORMAL = "NORMAL"
    LOW_STOCK = "LOW_STOCK"
    STOCK_OUT = "STOCK_OUT"
    ALERT = "ALERT"


class AlertType(str, Enum):
    """Actionable alert categories emitted by the fusion engine."""

    LOW_STOCK = "LOW_STOCK"
    STOCK_OUT = "STOCK_OUT"
    DISAGREEMENT_ALERT = "DISAGREEMENT_ALERT"
    FOREIGN_OBJECT = "FOREIGN_OBJECT"
    WEIGHT_ANOMALY = "WEIGHT_ANOMALY"
    SENSOR_OFFLINE = "SENSOR_OFFLINE"


@dataclass(frozen=True)
class DetectionBox:
    """Single object detection bounding box in pixel coordinates `[x1, y1, x2, y2]`."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "product"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectionBox:
        return cls(
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            x2=float(data["x2"]),
            y2=float(data["y2"]),
            confidence=float(data["confidence"]),
            class_id=int(data.get("class_id", 0)),
            class_name=str(data.get("class_name", "product")),
        )


@dataclass(frozen=True)
class WeightReading:
    """Load-cell measurement sample received from ESP32 / HX711 or simulator."""

    shelf_id: str = "shelf_01"
    raw_grams: float = 0.0
    filtered_grams: float = 0.0
    std_grams: float = 0.0
    is_settled: bool = True
    sensor_online: bool = True
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightReading:
        raw_val = float(data.get("raw_grams", data.get("filtered_grams", 0.0)))
        filt_val = float(data.get("filtered_grams", raw_val))
        return cls(
            shelf_id=str(data.get("shelf_id", "shelf_01")),
            raw_grams=raw_val,
            filtered_grams=filt_val,
            std_grams=float(data.get("std_grams", 0.0)),
            is_settled=bool(data.get("is_settled", True)),
            sensor_online=bool(data.get("sensor_online", True)),
            timestamp=str(data.get("timestamp", utc_now_iso())),
        )


@dataclass(frozen=True)
class VisionEstimate:
    """Visual product counting estimate from Tier-1 or Tier-2 YOLO inference."""

    shelf_id: str = "shelf_01"
    count: int = 0
    mean_conf: float = 0.0
    foreign_object_count: int = 0
    tier: int = 1
    latency_ms: float = 0.0
    boxes: tuple[DetectionBox, ...] = ()
    image_path: str | None = None
    camera_online: bool = True
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["boxes"] = [b.to_dict() for b in self.boxes]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VisionEstimate:
        raw_boxes = data.get("boxes", ()) or ()
        boxes = tuple(
            b if isinstance(b, DetectionBox) else DetectionBox.from_dict(b)
            for b in raw_boxes
        )
        return cls(
            shelf_id=str(data.get("shelf_id", "shelf_01")),
            count=int(data.get("count", 0)),
            mean_conf=float(data.get("mean_conf", 0.0)),
            foreign_object_count=int(data.get("foreign_object_count", 0)),
            tier=int(data.get("tier", 1)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            boxes=boxes,
            image_path=data.get("image_path"),
            camera_online=bool(data.get("camera_online", True)),
            timestamp=str(data.get("timestamp", utc_now_iso())),
        )


@dataclass(frozen=True)
class ShelfAlert:
    """Structured alert generated when a disagreement, anomaly, or stock issue occurs."""

    alert_type: AlertType
    severity: str  # "INFO", "WARNING", "CRITICAL"
    message: str
    shelf_id: str = "shelf_01"
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["alert_type"] = self.alert_type.value
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShelfAlert:
        return cls(
            alert_type=AlertType(data["alert_type"]),
            severity=str(data.get("severity", "WARNING")),
            message=str(data.get("message", "")),
            shelf_id=str(data.get("shelf_id", "shelf_01")),
            timestamp=str(data.get("timestamp", utc_now_iso())),
        )


@dataclass(frozen=True)
class FusionDecision:
    """Output decision of the Disagreement-Aware Sensor Fusion Engine at time t."""

    shelf_id: str
    vision_count: int
    weight_count: int
    final_count: int
    disagreement_score: float
    vision_confidence: float
    weight_confidence: float
    weight_grams: float
    residual_ratio: float
    disagreement_type: DisagreementType
    verification_triggered: bool
    active_tier: int
    shelf_status: ShelfStatus
    event_type: str  # "no_change", "pickup", "restock"
    delta_count: int
    alerts: tuple[ShelfAlert, ...] = ()
    explanation: str = ""
    image_path: str | None = None
    scenario_name: str | None = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["disagreement_type"] = self.disagreement_type.value
        payload["shelf_status"] = self.shelf_status.value
        payload["alerts"] = [a.to_dict() for a in self.alerts]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FusionDecision:
        raw_alerts = data.get("alerts", ()) or ()
        alerts = tuple(
            a if isinstance(a, ShelfAlert) else ShelfAlert.from_dict(a)
            for a in raw_alerts
        )
        return cls(
            shelf_id=str(data.get("shelf_id", "shelf_01")),
            vision_count=int(data["vision_count"]),
            weight_count=int(data["weight_count"]),
            final_count=int(data["final_count"]),
            disagreement_score=float(data["disagreement_score"]),
            vision_confidence=float(data["vision_confidence"]),
            weight_confidence=float(data["weight_confidence"]),
            weight_grams=float(data.get("weight_grams", 0.0)),
            residual_ratio=float(data.get("residual_ratio", 0.0)),
            disagreement_type=DisagreementType(data["disagreement_type"]),
            verification_triggered=bool(data["verification_triggered"]),
            active_tier=int(data.get("active_tier", 1)),
            shelf_status=ShelfStatus(data["shelf_status"]),
            event_type=str(data.get("event_type", "no_change")),
            delta_count=int(data.get("delta_count", 0)),
            alerts=alerts,
            explanation=str(data.get("explanation", "")),
            image_path=data.get("image_path"),
            scenario_name=data.get("scenario_name"),
            timestamp=str(data.get("timestamp", utc_now_iso())),
        )
