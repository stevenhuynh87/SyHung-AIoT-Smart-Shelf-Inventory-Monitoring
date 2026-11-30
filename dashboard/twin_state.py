"""Digital Twin State Management & Controller (Milestone M3).

Connects:
- `vision.slot_stream` (`ShelfSlotLayout`, `FrameSource`, `SlotStreamMonitor`, `FrameSlotAnalysis`)
- `fusion.slot_fusion` (`SlotConfig`, `DisagreementAwareSlotFusionEngine`, `ShelfFusionSnapshot`)
- `dashboard.mqtt_ingest` (`LiveMqttWeightSource`, `ReplayWeightSource`, `MqttPayloadEnvelope`)
- `dashboard.state_store` (`ShelfStateStore`, writing exclusively to
  `output/dashboard_logs/digital_twin_decisions.jsonl` when configured)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np
import pandas as pd

from dashboard.mqtt_ingest import (
    LiveMqttWeightSource,
    MqttConfig,
    MqttPayloadEnvelope,
    ReplayWeightSource,
)
from dashboard.state_store import ShelfStateStore
from fusion.disagreement_fusion import FusionConfig
from fusion.schemas import (
    DetectionBox,
    DisagreementType,
    ShelfStatus,
    VisionEstimate,
    WeightReading,
    utc_now_iso,
)
from fusion.slot_fusion import (
    AlertLevel,
    DisagreementAwareSlotFusionEngine,
    ShelfFusionSnapshot,
    SlotConfig,
    SlotFusionResult,
)
from vision.slot_stream import (
    FrameSlotAnalysis,
    FrameSource,
    ShelfSlotLayout,
    SlotStreamMonitor,
)

BORDER_COLORS: dict[str, str] = {
    "RED": "#e74c3c",
    "WARNING": "#f39c12",
    "NONE": "#2ecc71",
}


@dataclass(frozen=True)
class SlotTwinState:
    """Per-slot Digital Twin visual & diagnostic state for Streamlit rendering."""

    slot_id: str
    sku: str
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
    border_color_hex: str
    shelf_status: ShelfStatus
    event_type: str
    delta_count: int
    conflict_reasons: tuple[str, ...] = ()
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["disagreement_type"] = self.disagreement_type.value
        payload["shelf_status"] = self.shelf_status.value
        payload["conflict_reasons"] = list(self.conflict_reasons)
        return payload

    @classmethod
    def from_fusion_result(cls, res: SlotFusionResult, sku: str = "product") -> SlotTwinState:
        level: AlertLevel = "RED" if res.is_conflict or res.alert_level == "RED" else res.alert_level
        return cls(
            slot_id=res.slot_id,
            sku=sku,
            vision_count=res.vision_count,
            weight_count=res.weight_count,
            final_count=res.final_count,
            vision_confidence=res.vision_confidence,
            weight_confidence=res.weight_confidence,
            fused_confidence=res.fused_confidence,
            disagreement_score=res.disagreement_score,
            disagreement_type=res.disagreement_type,
            is_conflict=bool(res.is_conflict),
            alert_level=level,
            border_color_hex=BORDER_COLORS.get(level, "#2ecc71"),
            shelf_status=res.shelf_status,
            event_type=res.event_type,
            delta_count=res.delta_count,
            conflict_reasons=tuple(res.conflict_reasons),
            explanation=res.explanation,
        )


@dataclass(frozen=True)
class DigitalTwinSnapshot:
    """Complete Digital Twin snapshot for a single shelf cycle."""

    step_index: int
    shelf_id: str
    scenario_name: str
    mode: Literal["replay", "mqtt"]
    has_red_alert: bool
    alert_level: AlertLevel
    banner_message: str
    slots: tuple[SlotTwinState, ...]
    fusion_snapshot: ShelfFusionSnapshot
    frame_analysis: FrameSlotAnalysis
    annotated_rgb: np.ndarray
    mqtt_envelope: MqttPayloadEnvelope
    timestamp: str = field(default_factory=utc_now_iso)


class DigitalTwinController:
    """Orchestrates Vision Stream, Slot Fusion, MQTT/Replay Weight, and Digital Twin History."""

    def __init__(
        self,
        shelf_id: str = "shelf_01",
        num_slots: int = 3,
        unit_weight_g: float = 350.0,
        fusion_config: FusionConfig | None = None,
        mqtt_config: MqttConfig | None = None,
        labeling_dir: str | Path = "data/labeling",
        jsonl_path: str | Path | None = None,
        max_records: int = 200,
    ) -> None:
        self.shelf_id = shelf_id
        self.num_slots = max(1, int(num_slots))
        self.unit_weight_g = float(unit_weight_g)
        self.labeling_dir = Path(labeling_dir)

        self.layout = ShelfSlotLayout.horizontal_grid(
            shelf_id=self.shelf_id,
            num_slots=self.num_slots,
            slot_prefix="slot",
            expected_unit_weight_g=self.unit_weight_g,
        )
        self.slot_configs: tuple[SlotConfig, ...] = tuple(
            SlotConfig(
                slot_id=s.slot_id,
                label=f"{s.slot_id.upper()} ({s.sku})",
                roi_xyxy=s.roi_norm,
                unit_weight_g=s.expected_unit_weight_g,
                low_stock_threshold=1,
            )
            for s in self.layout.slots
        )
        self.fusion_config = fusion_config or FusionConfig(
            unit_weight_g=self.unit_weight_g,
            disagreement_threshold=0.5,
            vision_conf_threshold=0.55,
            residual_anomaly_threshold=0.22,
            low_stock_threshold=2,
            enable_tier2_verification=True,
        )
        self.fusion_engine = DisagreementAwareSlotFusionEngine(
            slots=self.slot_configs,
            fusion_config=self.fusion_config,
            shelf_id=self.shelf_id,
        )

        images_dir = self.labeling_dir / "images"
        self.sample_images: list[Path] = (
            sorted(
                p
                for p in images_dir.glob("*.*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            if images_dir.exists()
            else []
        )

        self.replay_source = ReplayWeightSource(
            shelf_id=self.shelf_id,
            num_slots=self.num_slots,
            unit_weight_g=self.unit_weight_g,
        )
        self.mqtt_source = LiveMqttWeightSource(
            config=mqtt_config or MqttConfig(shelf_id=self.shelf_id)
        )
        self.state_store = ShelfStateStore(
            max_records=max_records,
            jsonl_path=jsonl_path,
        )
        self._snapshots: list[DigitalTwinSnapshot] = []
        self._max_records = max(1, int(max_records))
        self._step_counter = 0

    def reset(self) -> None:
        """Reset fusion state and snapshot history."""
        self.fusion_engine.reset_state()
        self.state_store.clear()
        self._snapshots.clear()
        self._step_counter = 0

    def latest(self) -> DigitalTwinSnapshot | None:
        return self._snapshots[-1] if self._snapshots else None

    def history(self) -> list[DigitalTwinSnapshot]:
        return list(self._snapshots)

    def _load_frame_bgr(self, step_idx: int) -> tuple[np.ndarray, str]:
        """Load a real shelf image from `data/labeling/images/` or synthesize one."""
        if self.sample_images:
            img_path = self.sample_images[step_idx % len(self.sample_images)]
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                return bgr, str(img_path)

        # Synthetic 3-slot shelf canvas (480x720)
        canvas = np.full((480, 720, 3), 34, dtype=np.uint8)
        cv2.rectangle(canvas, (10, 360), (710, 385), (90, 100, 115), -1)
        return canvas, "synthetic://shelf_frame"

    def _build_boxes_for_slot_counts(
        self,
        slot_counts: Sequence[int],
        frame_width: int,
        frame_height: int,
        base_conf: float = 0.88,
        foreign_slot_idx: int | None = None,
    ) -> tuple[DetectionBox, ...]:
        """Generate spatial `DetectionBox` coordinates centered within each slot ROI."""
        boxes: list[DetectionBox] = []
        for idx, slot in enumerate(self.layout.slots):
            count = int(slot_counts[idx]) if idx < len(slot_counts) else 0
            rx1 = slot.roi_norm[0] * frame_width
            ry1 = slot.roi_norm[1] * frame_height
            rx2 = slot.roi_norm[2] * frame_width
            ry2 = slot.roi_norm[3] * frame_height
            slot_w = max(20.0, rx2 - rx1)
            slot_h = max(40.0, ry2 - ry1)

            for item_i in range(max(0, count)):
                bx_w = min(75.0, slot_w * 0.34)
                bx_h = min(190.0, slot_h * 0.45)
                cx = rx1 + slot_w * ((item_i + 1) / (count + 1))
                cy = ry1 + slot_h * (0.52 + 0.05 * (item_i % 2))
                x1 = max(rx1 + 4.0, cx - bx_w / 2.0)
                y1 = max(ry1 + 8.0, cy - bx_h / 2.0)
                x2 = min(rx2 - 4.0, cx + bx_w / 2.0)
                y2 = min(ry2 - 8.0, cy + bx_h / 2.0)
                conf = float(np.clip(base_conf - 0.02 * (item_i % 3), 0.15, 0.99))
                boxes.append(
                    DetectionBox(
                        x1=round(x1, 1),
                        y1=round(y1, 1),
                        x2=round(x2, 1),
                        y2=round(y2, 1),
                        confidence=round(conf, 4),
                        class_id=0,
                        class_name="product",
                    )
                )

            if foreign_slot_idx is not None and idx == foreign_slot_idx:
                fx1 = rx1 + slot_w * 0.55
                fy1 = ry1 + slot_h * 0.65
                fx2 = min(rx2 - 6.0, fx1 + slot_w * 0.35)
                fy2 = min(ry2 - 6.0, fy1 + slot_h * 0.22)
                boxes.append(
                    DetectionBox(
                        x1=round(fx1, 1),
                        y1=round(fy1, 1),
                        x2=round(fx2, 1),
                        y2=round(fy2, 1),
                        confidence=0.90,
                        class_id=1,
                        class_name="foreign_object",
                    )
                )
        return tuple(boxes)

    def _scenario_vision_counts(
        self,
        scenario_key: str,
    ) -> tuple[list[int], list[int], float, int | None]:
        """Return `(tier1_slot_counts, tier2_slot_counts, base_conf, foreign_slot_idx)`."""
        if scenario_key == "normal_agreement":
            return [2, 1, 1], [2, 1, 1], 0.89, None
        if scenario_key == "occlusion_tier2":
            # Slot 2 has 2 cans on scale; Tier-1 sees 1 can, Tier-2 recovers 2 cans
            return [2, 1, 1], [2, 2, 1], 0.84, None
        if scenario_key == "severe_occlusion_fusion":
            # Slot 2 has 2 cans on scale; both Tier-1 and Tier-2 see only 1 can -> RED conflict
            return [2, 1, 1], [2, 1, 1], 0.76, None
        if scenario_key == "hand_leaning":
            # 3 cans [1, 1, 1], hand presses on slot 2
            return [1, 1, 1], [1, 1, 1], 0.88, None
        if scenario_key == "foreign_object":
            # 3 cans [1, 1, 1] + foreign object in slot 3
            return [1, 1, 1], [1, 1, 1], 0.87, min(2, self.num_slots - 1)
        if scenario_key == "slot_conflict":
            # Slot 2 weight has 2 cans while vision sees 1 with low confidence
            return [2, 1, 1], [2, 1, 1], 0.65, None
        if scenario_key == "low_stock":
            return [1, 0, 0], [1, 0, 0], 0.91, None
        if scenario_key == "stock_out":
            return [0, 0, 0], [0, 0, 0], 0.0, None
        return [1, 1, 1], [1, 1, 1], 0.86, None

    def step_scenario(self, scenario_key: str = "normal_agreement") -> DigitalTwinSnapshot:
        """Execute a deterministic replay scenario end-to-end across M1 -> M2 -> M3."""
        envelope = self.replay_source.next_payload(scenario_key=scenario_key)
        frame_bgr, frame_uri = self._load_frame_bgr(self._step_counter)
        h, w = frame_bgr.shape[:2]

        t1_counts, t2_counts, base_conf, foreign_idx = self._scenario_vision_counts(scenario_key)

        def _predict_fn(img: np.ndarray, tier: int) -> VisionEstimate:
            counts = t2_counts if int(tier) == 2 else t1_counts
            conf = min(0.98, base_conf + (0.06 if int(tier) == 2 and base_conf > 0 else 0.0))
            boxes = self._build_boxes_for_slot_counts(
                slot_counts=counts,
                frame_width=w,
                frame_height=h,
                base_conf=conf,
                foreign_slot_idx=foreign_idx,
            )
            prod_boxes = [b for b in boxes if b.class_id == 0]
            for_boxes = [b for b in boxes if b.class_id == 1]
            mean_c = float(np.mean([b.confidence for b in prod_boxes])) if prod_boxes else 0.0
            return VisionEstimate(
                shelf_id=self.shelf_id,
                count=len(prod_boxes),
                mean_conf=round(mean_c, 4),
                foreign_object_count=len(for_boxes),
                tier=int(tier),
                latency_ms=42.5 if int(tier) == 2 else 17.8,
                boxes=boxes,
                image_path=frame_uri,
                camera_online=True,
            )

        monitor = SlotStreamMonitor(layout=self.layout, predict_fn=_predict_fn)
        t1_analysis = monitor.process_frame(
            frame_bgr=frame_bgr,
            tier=1,
            frame_index=self._step_counter,
            source_type="image_dir",
            source_uri=frame_uri,
        )

        captured_t2: list[FrameSlotAnalysis] = []

        def _tier2_re_infer() -> FrameSlotAnalysis:
            t2 = monitor.process_frame(
                frame_bgr=frame_bgr,
                tier=2,
                frame_index=self._step_counter,
                source_type="image_dir",
                source_uri=frame_uri,
            )
            captured_t2.append(t2)
            return t2

        fusion_snap = self.fusion_engine.fuse_frame(
            slot_inputs=t1_analysis,
            shelf_weight=envelope.reading,
            slot_weights=envelope.slot_readings or None,
            re_infer_fn=_tier2_re_infer,
            scenario_name=scenario_key,
        )
        active_analysis = captured_t2[-1] if captured_t2 else t1_analysis
        return self._record_snapshot(
            mode="replay",
            scenario_name=scenario_key,
            frame_bgr=frame_bgr,
            monitor=monitor,
            analysis=active_analysis,
            fusion_snap=fusion_snap,
            envelope=envelope,
        )

    def step_live_mqtt(
        self,
        envelope: MqttPayloadEnvelope | None = None,
        frame_bgr: np.ndarray | None = None,
        vision_monitor: SlotStreamMonitor | None = None,
    ) -> DigitalTwinSnapshot:
        """Process a live MQTT weight message paired with a camera stream frame."""
        if envelope is None:
            drained = self.mqtt_source.drain(max_items=10)
            envelope = drained[-1] if drained else self.mqtt_source.latest()
        if envelope is None:
            envelope = self.replay_source.next_payload("normal_agreement")

        if frame_bgr is None:
            frame_bgr, frame_uri = self._load_frame_bgr(self._step_counter)
        else:
            frame_uri = "live://camera_stream"

        if vision_monitor is None:
            h, w = frame_bgr.shape[:2]
            est_total = max(0, int(round(envelope.reading.filtered_grams / self.unit_weight_g)))
            q, r = divmod(est_total, self.num_slots)
            counts = [q + (1 if i < r else 0) for i in range(self.num_slots)]

            def _live_predict(img: np.ndarray, tier: int) -> VisionEstimate:
                boxes = self._build_boxes_for_slot_counts(counts, w, h, base_conf=0.88)
                return VisionEstimate(
                    shelf_id=self.shelf_id,
                    count=sum(counts),
                    mean_conf=0.88 if sum(counts) > 0 else 0.0,
                    foreign_object_count=0,
                    tier=int(tier),
                    latency_ms=19.2,
                    boxes=boxes,
                    image_path=frame_uri,
                    camera_online=True,
                )

            vision_monitor = SlotStreamMonitor(layout=self.layout, predict_fn=_live_predict)

        t1_analysis = vision_monitor.process_frame(
            frame_bgr=frame_bgr,
            tier=1,
            frame_index=self._step_counter,
            source_type="camera",
            source_uri=frame_uri,
        )
        fusion_snap = self.fusion_engine.fuse_frame(
            slot_inputs=t1_analysis,
            shelf_weight=envelope.reading,
            slot_weights=envelope.slot_readings or None,
            re_infer_fn=lambda: vision_monitor.process_frame(
                frame_bgr=frame_bgr,
                tier=2,
                frame_index=self._step_counter,
                source_type="camera",
                source_uri=frame_uri,
            ),
            scenario_name="live_mqtt",
        )
        return self._record_snapshot(
            mode="mqtt",
            scenario_name="live_mqtt",
            frame_bgr=frame_bgr,
            monitor=vision_monitor,
            analysis=t1_analysis,
            fusion_snap=fusion_snap,
            envelope=envelope,
        )

    def _record_snapshot(
        self,
        mode: Literal["replay", "mqtt"],
        scenario_name: str,
        frame_bgr: np.ndarray,
        monitor: SlotStreamMonitor,
        analysis: FrameSlotAnalysis,
        fusion_snap: ShelfFusionSnapshot,
        envelope: MqttPayloadEnvelope,
    ) -> DigitalTwinSnapshot:
        self._step_counter += 1
        sku_map = {s.slot_id: s.sku for s in self.layout.slots}
        slot_twins = tuple(
            SlotTwinState.from_fusion_result(res, sku=sku_map.get(res.slot_id, "product"))
            for res in fusion_snap.slot_results
        )
        conflict_slot_ids = {s.slot_id for s in slot_twins if s.is_conflict or s.alert_level == "RED"}
        annotated_rgb = monitor.annotate_slots(
            frame_bgr=frame_bgr,
            analysis=analysis,
            conflict_slots=conflict_slot_ids,
        )

        has_red = bool(fusion_snap.has_conflict or fusion_snap.alert_level == "RED" or conflict_slot_ids)
        alert_lvl: AlertLevel = "RED" if has_red else fusion_snap.alert_level
        if has_red:
            flagged = ", ".join(sorted(conflict_slot_ids)) or self.shelf_id
            banner = (
                f"🚨 CẢNH BÁO ĐỎ (CONFLICT ALERT) TẠI [{flagged}]: "
                f"{fusion_snap.disagreement_type.value} — {fusion_snap.explanation}"
            )
        elif alert_lvl == "WARNING":
            banner = f"⚠️ CẢNH BÁO TỒN KHO: {fusion_snap.shelf_status.value} — {fusion_snap.explanation}"
        else:
            banner = f"✅ KỆ HÀNG ĐỒNG THUẬN (AGREEMENT): Tổng tồn kho = {fusion_snap.total_final_count} sản phẩm."

        self.state_store.append(
            decision=fusion_snap.shelf_decision,
            vision=analysis.vision_estimate,
            weight=envelope.reading,
        )

        snap = DigitalTwinSnapshot(
            step_index=self._step_counter,
            shelf_id=self.shelf_id,
            scenario_name=scenario_name,
            mode=mode,
            has_red_alert=has_red,
            alert_level=alert_lvl,
            banner_message=banner,
            slots=slot_twins,
            fusion_snapshot=fusion_snap,
            frame_analysis=analysis,
            annotated_rgb=annotated_rgb,
            mqtt_envelope=envelope,
        )
        self._snapshots.append(snap)
        if len(self._snapshots) > self._max_records:
            self._snapshots = self._snapshots[-self._max_records :]
        return snap

    def run_demo_sequence(self) -> list[DigitalTwinSnapshot]:
        """Run all replay scenarios to populate the Digital Twin timeline."""
        out: list[DigitalTwinSnapshot] = []
        for key in ReplayWeightSource.SCENARIO_KEYS:
            out.append(self.step_scenario(key))
        return out

    def to_slot_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame of the latest per-slot Digital Twin states."""
        curr = self.latest()
        if curr is None:
            return pd.DataFrame()
        return pd.DataFrame([s.to_dict() for s in curr.slots])

    def to_timeline_dataframe(self) -> pd.DataFrame:
        """Return a chronological DataFrame of shelf-level and slot-conflict metrics."""
        rows: list[dict[str, Any]] = []
        for snap in self._snapshots:
            fs = snap.fusion_snapshot
            rows.append(
                {
                    "step_index": snap.step_index,
                    "timestamp": snap.timestamp,
                    "mode": snap.mode,
                    "scenario_name": snap.scenario_name,
                    "total_vision_count": fs.total_vision_count,
                    "total_weight_count": fs.total_weight_count,
                    "total_final_count": fs.total_final_count,
                    "weight_grams": fs.weight_grams,
                    "disagreement_type": fs.disagreement_type.value,
                    "alert_level": snap.alert_level,
                    "has_red_alert": snap.has_red_alert,
                    "verification_triggered": fs.verification_triggered,
                    "conflict_slots": ", ".join(s.slot_id for s in snap.slots if s.is_conflict),
                }
            )
        return pd.DataFrame(rows)
