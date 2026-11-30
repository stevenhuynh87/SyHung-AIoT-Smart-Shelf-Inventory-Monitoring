"""Core Disagreement-Aware Vision and Weight Sensor Fusion Engine.

Implements the two main technical contributions of the thesis:
1. Vision-Weight Adaptive Sensor Fusion using confidence & physical multiple consistency.
2. Disagreement-Aware Two-Tier Verification ($D_t = |\\hat{N}_{v,t} - \\hat{N}_{w,t}| > \\tau_D$
   or $C_v < \\tau_c$ triggers high-resolution Tier-2 re-inference).

Reuses `derive_inventory_events` from `fusion.metrics` (read-only import, zero modification
to existing files).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from fusion.metrics import derive_inventory_events
from fusion.schemas import (
    AlertType,
    DisagreementType,
    FusionDecision,
    ShelfAlert,
    ShelfStatus,
    VisionEstimate,
    WeightReading,
)
from fusion.weight_estimator import WeightCountEstimator, WeightEstimateResult


@dataclass
class FusionConfig:
    """Hyperparameters for the Disagreement-Aware Sensor Fusion Engine."""

    unit_weight_g: float = 350.0
    tare_offset_g: float = 0.0
    zero_deadband_g: float = 35.0
    disagreement_threshold: float = 0.5
    vision_conf_threshold: float = 0.55
    residual_anomaly_threshold: float = 0.22
    low_stock_threshold: int = 2
    enable_tier2_verification: bool = True


class DisagreementFusionEngine:
    """Stateful Disagreement-Aware Sensor Fusion Engine for AIoT Smart Shelf."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()
        self.weight_estimator = WeightCountEstimator(
            unit_weight_g=self.config.unit_weight_g,
            tare_offset_g=self.config.tare_offset_g,
            zero_deadband_g=self.config.zero_deadband_g,
            max_residual_ratio=self.config.residual_anomaly_threshold,
        )
        self._prev_counts: dict[str, int] = {}

    def get_previous_count(self, shelf_id: str) -> int | None:
        """Return last committed inventory count for `shelf_id`, or None if first frame."""
        return self._prev_counts.get(shelf_id)

    def reset_state(self, shelf_id: str | None = None) -> None:
        """Reset tracked inventory history for one or all shelves."""
        if shelf_id is None:
            self._prev_counts.clear()
        else:
            self._prev_counts.pop(shelf_id, None)

    @staticmethod
    def _effective_vision_confidence(vision: VisionEstimate) -> float:
        """Compute effective visual confidence C_v in [0, 1]."""
        if not vision.camera_online:
            return 0.0
        if vision.count == 0 and vision.mean_conf == 0.0:
            # An online camera observing an empty shelf with 0 detections has high certainty
            return 0.90
        return float(max(0.0, min(1.0, vision.mean_conf)))

    def should_trigger_verification(
        self,
        vision: VisionEstimate,
        weight_est: WeightEstimateResult,
    ) -> bool:
        """Determine whether Tier-2 High-Resolution Verification should be triggered."""
        if not self.config.enable_tier2_verification:
            return False
        d_t = abs(vision.count - weight_est.estimated_count)
        c_v = self._effective_vision_confidence(vision)
        if d_t > self.config.disagreement_threshold:
            return True
        if vision.count > 0 and c_v < self.config.vision_conf_threshold:
            return True
        return False

    def fuse(
        self,
        vision: VisionEstimate,
        weight: WeightReading,
        re_infer_fn: Callable[[], VisionEstimate] | None = None,
        scenario_name: str | None = None,
    ) -> FusionDecision:
        """Fuse visual and weight estimates with two-tier disagreement-aware verification."""
        shelf_id = vision.shelf_id or weight.shelf_id or "shelf_01"
        w_est = self.weight_estimator.estimate(weight)

        verification_triggered = False
        active_vision = vision

        if self.should_trigger_verification(vision, w_est):
            verification_triggered = True
            if re_infer_fn is not None:
                tier2_vision = re_infer_fn()
                if tier2_vision is not None:
                    active_vision = tier2_vision

        n_v = int(active_vision.count)
        n_w = int(w_est.estimated_count)
        c_v = self._effective_vision_confidence(active_vision)
        c_w = float(w_est.confidence)
        d_t = float(abs(n_v - n_w))
        alerts: list[ShelfAlert] = []

        # Sensor health check
        if not active_vision.camera_online or not weight.sensor_online:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.SENSOR_OFFLINE,
                    severity="CRITICAL",
                    message=(
                        f"Mất kết nối cảm biến (camera_online={active_vision.camera_online}, "
                        f"weight_online={weight.sensor_online})."
                    ),
                    shelf_id=shelf_id,
                )
            )

        # Foreign object detection check (from YOLO class `foreign_object`)
        has_visual_foreign = active_vision.foreign_object_count > 0
        if has_visual_foreign:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.FOREIGN_OBJECT,
                    severity="WARNING",
                    message=(
                        f"Camera phát hiện {active_vision.foreign_object_count} vật thể lạ "
                        "(foreign_object) trên kệ."
                    ),
                    shelf_id=shelf_id,
                )
            )

        # Classify Disagreement Taxonomy and compute adaptive final_count
        if not weight.is_settled:
            disagreement_type = DisagreementType.WEIGHT_UNSTABLE
            final_count = n_v if active_vision.camera_online else self._prev_counts.get(shelf_id, n_w)
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.WEIGHT_ANOMALY,
                    severity="WARNING",
                    message=(
                        f"Tín hiệu Loadcell đang dao động (std={weight.std_grams:.1f}g, "
                        "is_settled=False). Tạm giữ kết quả Vision để chống nhiễu lực tỳ."
                    ),
                    shelf_id=shelf_id,
                )
            )
            explanation = (
                f"Loadcell chưa ổn định (std={weight.std_grams:.1f}g). "
                f"Ưu tiên số đếm Vision ({final_count} sản phẩm)."
            )

        elif has_visual_foreign or (w_est.is_anomalous_multiple and n_w != n_v):
            disagreement_type = DisagreementType.FOREIGN_OBJECT_OR_LEANING
            final_count = n_v
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="WARNING",
                    message=(
                        f"Phát hiện bất đồng do dị vật / lực tỳ: Vision={n_v}, "
                        f"Weight={w_est.net_grams:.0f}g (sai số dư r_w={w_est.residual_ratio:.2f})."
                    ),
                    shelf_id=shelf_id,
                )
            )
            explanation = (
                f"Trọng lượng {w_est.net_grams:.0f}g lệch chuẩn bội số SKU "
                f"(r_w={w_est.residual_ratio:.2f}) hoặc có vật lạ. Chốt theo Vision ({final_count})."
            )

        elif d_t <= self.config.disagreement_threshold:
            if c_v < self.config.vision_conf_threshold and n_v > 0:
                disagreement_type = DisagreementType.LOW_CONFIDENCE_VISION
                final_count = n_w
                explanation = (
                    f"Vision và Loadcell khớp nhau ({final_count} sản phẩm) nhưng độ tin cậy "
                    f"Vision thấp (C_v={c_v:.2f} < {self.config.vision_conf_threshold:.2f}); "
                    f"được xác nhận bởi Loadcell (C_w={c_w:.2f})."
                )
            else:
                disagreement_type = DisagreementType.AGREEMENT
                final_count = n_v
                tier_note = (
                    " sau khi chạy Tier-2 Verification"
                    if verification_triggered and active_vision.tier == 2
                    else ""
                )
                explanation = (
                    f"Đồng thuận hoàn toàn{tier_note}: Vision ({n_v}) == Loadcell ({n_w}) "
                    f"với C_v={c_v:.2f}, C_w={c_w:.2f}."
                )

        elif n_w > n_v:
            # Weight indicates more items than visible -> Occlusion suspected
            disagreement_type = DisagreementType.VISION_OCCLUSION_SUSPECTED
            # When weight is settled and cleanly matches an integer SKU multiple, boost weight authority
            effective_cw = c_w * (1.35 if not w_est.is_anomalous_multiple else 0.8)
            denom = max(1e-6, c_v + effective_cw)
            final_count = int(round((c_v * n_v + effective_cw * n_w) / denom))
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="WARNING",
                    message=(
                        f"Nghi ngờ che khuất (Occlusion): Vision đếm {n_v} nhưng Loadcell ổn định "
                        f"ở {w_est.net_grams:.0f}g (~{n_w} sản phẩm). Fusion bù thành {final_count}."
                    ),
                    shelf_id=shelf_id,
                )
            )
            explanation = (
                f"Che khuất sau Tier-{active_vision.tier}: Vision={n_v} (C_v={c_v:.2f}) < "
                f"Loadcell={n_w} (C_w={c_w:.2f}, W={w_est.net_grams:.0f}g). "
                f"Fusion khôi phục số lượng tồn kho = {final_count}."
            )

        else:
            # n_v > n_w: Vision sees more boxes than physical weight supports
            disagreement_type = DisagreementType.VISION_OVERCOUNT_OR_LIGHT_SWAP
            denom = max(1e-6, c_v + c_w)
            final_count = int(round((c_v * n_v + c_w * n_w) / denom))
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.DISAGREEMENT_ALERT,
                    severity="WARNING",
                    message=(
                        f"Bất đồng Vision > Weight: Vision đếm {n_v} nhưng Loadcell chỉ đo được "
                        f"{w_est.net_grams:.0f}g (~{n_w} sản phẩm). Kết quả Fusion = {final_count}."
                    ),
                    shelf_id=shelf_id,
                )
            )
            explanation = (
                f"Vision ({n_v}) > Loadcell ({n_w}, W={w_est.net_grams:.0f}g). "
                f"Có thể đếm trùng box hoặc vỏ rỗng. Fusion cân bằng theo độ tin cậy = {final_count}."
            )

        # Derive temporal inventory change event using S02-C1 `derive_inventory_events`
        prev_count = self._prev_counts.get(shelf_id, final_count)
        event_type = derive_inventory_events([prev_count], [final_count], delta_threshold=0)[0]
        delta_count = int(final_count - prev_count)
        self._prev_counts[shelf_id] = final_count

        # Stock level alerts and shelf status
        if final_count <= 0:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.STOCK_OUT,
                    severity="CRITICAL",
                    message=f"HẾT HÀNG (Stock-Out) tại kệ {shelf_id}: Số lượng tồn kho = 0.",
                    shelf_id=shelf_id,
                )
            )
            shelf_status = ShelfStatus.STOCK_OUT
        elif final_count <= self.config.low_stock_threshold:
            alerts.append(
                ShelfAlert(
                    alert_type=AlertType.LOW_STOCK,
                    severity="WARNING",
                    message=(
                        f"SẮP HẾT HÀNG (Low Stock) tại kệ {shelf_id}: "
                        f"Chỉ còn {final_count} sản phẩm (ngưỡng <= {self.config.low_stock_threshold})."
                    ),
                    shelf_id=shelf_id,
                )
            )
            shelf_status = (
                ShelfStatus.ALERT
                if disagreement_type != DisagreementType.AGREEMENT
                else ShelfStatus.LOW_STOCK
            )
        elif disagreement_type != DisagreementType.AGREEMENT:
            shelf_status = ShelfStatus.ALERT
        else:
            shelf_status = ShelfStatus.NORMAL

        return FusionDecision(
            shelf_id=shelf_id,
            vision_count=n_v,
            weight_count=n_w,
            final_count=final_count,
            disagreement_score=round(d_t, 3),
            vision_confidence=round(c_v, 4),
            weight_confidence=round(c_w, 4),
            weight_grams=round(w_est.net_grams, 2),
            residual_ratio=round(w_est.residual_ratio, 4),
            disagreement_type=disagreement_type,
            verification_triggered=bool(verification_triggered),
            active_tier=int(active_vision.tier),
            shelf_status=shelf_status,
            event_type=event_type,
            delta_count=delta_count,
            alerts=tuple(alerts),
            explanation=explanation,
            image_path=active_vision.image_path,
            scenario_name=scenario_name,
        )
