"""Hardware-Free Interactive Smart Shelf Simulator for Dashboard & Testing.

Replays realistic multi-modal scenarios (Agreement, Tier-2 Occlusion Recovery,
Severe Occlusion Compensation, Hand Leaning, Foreign Object, Low Stock, Stock-Out)
using the real annotated shelf images in `data/labeling/` (with synthetic fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dashboard.state_store import ShelfStateRecord, ShelfStateStore
from fusion.pipeline_service import SmartShelfPipeline
from fusion.schemas import DetectionBox, VisionEstimate, WeightReading
from vision.detector_service import ShelfVisionDetector


@dataclass(frozen=True)
class ScenarioSpec:
    """Metadata describing a predefined interactive simulation scenario."""

    key: str
    title: str
    description: str
    target_gt_count: int


SCENARIO_CATALOG: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        key="normal_agreement",
        title="1. Đồng thuận chuẩn (Normal Agreement - 4 lon)",
        description="Camera (Tier-1) và Loadcell cùng nhận diện chính xác 4 lon nước (~1400g). Chấp nhận ngay ở Tier-1.",
        target_gt_count=4,
    ),
    ScenarioSpec(
        key="occlusion_tier2",
        title="2. Che khuất nhẹ -> Tier-2 khôi phục (5 lon)",
        description="Tier-1 chỉ thấy 4/5 lon trong khi cân báo 1750g (5 lon) -> Kích hoạt Tier-2 High-Res phát hiện đủ 5 lon.",
        target_gt_count=5,
    ),
    ScenarioSpec(
        key="severe_occlusion_fusion",
        title="3. Che khuất hoàn toàn -> Loadcell bù tồn kho (5 lon)",
        description="1 lon bị khuất 100% sau hàng trước (Vision Tier-2 vẫn thấy 4 lon), nhưng Loadcell ổn định đúng bội số 5 lon (1750g) -> Fusion bù thành 5 lon.",
        target_gt_count=5,
    ),
    ScenarioSpec(
        key="hand_leaning",
        title="4. Khách tỳ tay lên kệ (Unstable Weight Spike)",
        description="Kệ có 3 lon (1050g), khách tỳ tay làm cân vọt lên 1890g kèm dao động lớn (std=18.4g, unsettled) -> Giữ nguyên tồn kho Vision = 3.",
        target_gt_count=3,
    ),
    ScenarioSpec(
        key="foreign_object",
        title="5. Đặt dị vật lên kệ (Foreign Object - Điện thoại 165g)",
        description="Kệ có 3 lon + khách để quên vật lạ 165g (tổng 1215g, lệch chuẩn bội số r_w=0.47) -> Cảnh báo FOREIGN_OBJECT, không cộng nhầm tồn kho.",
        target_gt_count=3,
    ),
    ScenarioSpec(
        key="low_stock",
        title="6. Sắp hết hàng (Low Stock - Còn 1 lon)",
        description="Khách lấy hàng chỉ còn 1 lon trên kệ (350g) -> Phát cảnh báo LOW_STOCK.",
        target_gt_count=1,
    ),
    ScenarioSpec(
        key="stock_out",
        title="7. Hết hàng hoàn toàn (Stock-Out - 0 lon)",
        description="Lon cuối cùng được lấy khỏi kệ (W=2g trong vùng deadband) -> Phát cảnh báo CRITICAL STOCK_OUT.",
        target_gt_count=0,
    ),
)


class SmartShelfSimulator:
    """Interactive scenario runner linking real shelf images to `SmartShelfPipeline`."""

    def __init__(
        self,
        pipeline: SmartShelfPipeline,
        store: ShelfStateStore,
        labeling_dir: str | Path = "data/labeling",
    ) -> None:
        self.pipeline = pipeline
        self.store = store
        self.labeling_dir = Path(labeling_dir)
        self._samples_by_count: dict[int, tuple[Path, Path]] = {}
        self._index_labeled_samples()

    def _index_labeled_samples(self) -> None:
        images_dir = self.labeling_dir / "images"
        labels_dir = self.labeling_dir / "labels"
        if not images_dir.exists() or not labels_dir.exists():
            return

        for img_path in sorted(images_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [
                ln.strip()
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            product_count = sum(1 for ln in lines if ln.split()[0] in {"0", "0.0"})
            if product_count > 0 and product_count not in self._samples_by_count:
                self._samples_by_count[product_count] = (img_path, lbl_path)

    def _pick_sample(self, desired_count: int) -> tuple[Path | None, Path | None]:
        if desired_count in self._samples_by_count:
            return self._samples_by_count[desired_count]
        if not self._samples_by_count:
            return None, None
        closest = min(self._samples_by_count.keys(), key=lambda c: abs(c - desired_count))
        return self._samples_by_count[closest]

    def _build_vision_estimate(
        self,
        target_count: int,
        tier: int,
        conf: float,
        drop_boxes: int = 0,
        inject_foreign: bool = False,
        latency_ms: float = 18.0,
    ) -> VisionEstimate:
        shelf_id = self.pipeline.shelf_id
        if target_count <= 0:
            sample_img, _ = self._pick_sample(1)
            return VisionEstimate(
                shelf_id=shelf_id,
                count=0,
                mean_conf=0.0,
                foreign_object_count=1 if inject_foreign else 0,
                tier=tier,
                latency_ms=latency_ms,
                boxes=(),
                image_path=str(sample_img) if sample_img else None,
                camera_online=True,
            )

        img_path, lbl_path = self._pick_sample(target_count)
        if img_path is not None and lbl_path is not None:
            est = ShelfVisionDetector.estimate_from_yolo_label_file(
                image_path=img_path,
                label_path=lbl_path,
                shelf_id=shelf_id,
                tier=tier,
                simulated_conf=conf,
                drop_boxes=drop_boxes,
                inject_foreign_box=inject_foreign,
                latency_ms=latency_ms,
            )
            # Ensure exact deterministic count even if closest sample had a different box count
            expected_count = max(0, target_count - drop_boxes)
            if est.count == expected_count:
                return est

        # Synthetic fallback when running in isolated test environments without data/labeling
        visible = max(0, target_count - drop_boxes)
        boxes = [
            DetectionBox(
                x1=40.0 + i * 95.0,
                y1=120.0,
                x2=115.0 + i * 95.0,
                y2=340.0,
                confidence=round(conf, 4),
                class_id=0,
                class_name="product",
            )
            for i in range(visible)
        ]
        if inject_foreign:
            boxes.append(
                DetectionBox(
                    x1=420.0,
                    y1=220.0,
                    x2=530.0,
                    y2=350.0,
                    confidence=0.89,
                    class_id=1,
                    class_name="foreign_object",
                )
            )
        return VisionEstimate(
            shelf_id=shelf_id,
            count=visible,
            mean_conf=round(conf if visible > 0 else 0.0, 4),
            foreign_object_count=1 if inject_foreign else 0,
            tier=tier,
            latency_ms=latency_ms,
            boxes=tuple(boxes),
            image_path=str(img_path) if img_path else None,
            camera_online=True,
        )

    def run_scenario(self, scenario_key: str) -> ShelfStateRecord:
        """Execute one predefined scenario through the pipeline and store the result."""
        shelf_id = self.pipeline.shelf_id
        unit_w = self.pipeline.engine.config.unit_weight_g

        if scenario_key == "normal_agreement":
            n_true = 4
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=n_true * unit_w + 1.4,
                filtered_grams=n_true * unit_w + 0.8,
                std_grams=1.1,
                is_settled=True,
                sensor_online=True,
            )
            t1_fn = lambda: self._build_vision_estimate(n_true, tier=1, conf=0.88, latency_ms=17.4)
            t2_fn = lambda: self._build_vision_estimate(n_true, tier=2, conf=0.93, latency_ms=41.2)

        elif scenario_key == "occlusion_tier2":
            n_true = 5
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=n_true * unit_w + 2.0,
                filtered_grams=n_true * unit_w + 1.2,
                std_grams=1.3,
                is_settled=True,
                sensor_online=True,
            )
            # Tier-1 misses 1 occluded back-row can; Tier-2 high-res recovers all 5 cans
            t1_fn = lambda: self._build_vision_estimate(
                n_true, tier=1, conf=0.81, drop_boxes=1, latency_ms=18.2
            )
            t2_fn = lambda: self._build_vision_estimate(
                n_true, tier=2, conf=0.91, drop_boxes=0, latency_ms=44.6
            )

        elif scenario_key == "severe_occlusion_fusion":
            n_true = 5
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=n_true * unit_w - 0.8,
                filtered_grams=n_true * unit_w - 0.5,
                std_grams=1.0,
                is_settled=True,
                sensor_online=True,
            )
            # Both Tier-1 and Tier-2 miss 1 completely occluded can; settled weight compensates
            t1_fn = lambda: self._build_vision_estimate(
                n_true, tier=1, conf=0.72, drop_boxes=1, latency_ms=18.0
            )
            t2_fn = lambda: self._build_vision_estimate(
                n_true, tier=2, conf=0.76, drop_boxes=1, latency_ms=43.8
            )

        elif scenario_key == "hand_leaning":
            n_true = 3
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=n_true * unit_w + 840.0,
                filtered_grams=n_true * unit_w + 790.0,
                std_grams=18.4,
                is_settled=False,
                sensor_online=True,
            )
            t1_fn = lambda: self._build_vision_estimate(n_true, tier=1, conf=0.87, latency_ms=17.9)
            t2_fn = lambda: self._build_vision_estimate(n_true, tier=2, conf=0.90, latency_ms=42.1)

        elif scenario_key == "foreign_object":
            n_true = 3
            # 3 cans (1050g) + 165g smartphone = 1215g (residual = 165/350 = 0.47)
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=n_true * unit_w + 166.5,
                filtered_grams=n_true * unit_w + 165.0,
                std_grams=1.5,
                is_settled=True,
                sensor_online=True,
            )
            t1_fn = lambda: self._build_vision_estimate(
                n_true, tier=1, conf=0.86, inject_foreign=True, latency_ms=19.1
            )
            t2_fn = lambda: self._build_vision_estimate(
                n_true, tier=2, conf=0.90, inject_foreign=True, latency_ms=45.0
            )

        elif scenario_key == "low_stock":
            n_true = 1
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=unit_w + 1.0,
                filtered_grams=unit_w + 0.5,
                std_grams=0.9,
                is_settled=True,
                sensor_online=True,
            )
            t1_fn = lambda: self._build_vision_estimate(n_true, tier=1, conf=0.92, latency_ms=16.5)
            t2_fn = lambda: self._build_vision_estimate(n_true, tier=2, conf=0.94, latency_ms=39.8)

        elif scenario_key == "stock_out":
            n_true = 0
            weight = WeightReading(
                shelf_id=shelf_id,
                raw_grams=2.1,
                filtered_grams=1.8,
                std_grams=0.4,
                is_settled=True,
                sensor_online=True,
            )
            t1_fn = lambda: self._build_vision_estimate(0, tier=1, conf=0.0, latency_ms=15.2)
            t2_fn = lambda: self._build_vision_estimate(0, tier=2, conf=0.0, latency_ms=36.0)

        else:
            raise ValueError(f"Unknown scenario_key: {scenario_key!r}")

        decision, active_vision = self.pipeline.step(
            weight=weight,
            tier1_vision_fn=t1_fn,
            tier2_vision_fn=t2_fn,
            force_vision=True,
            scenario_name=scenario_key,
        )
        return self.store.append(decision=decision, vision=active_vision, weight=weight)

    def run_full_demo_sequence(self) -> list[ShelfStateRecord]:
        """Run all 7 scenarios in sequence to populate a complete timeline on the dashboard."""
        records: list[ShelfStateRecord] = []
        for spec in SCENARIO_CATALOG:
            records.append(self.run_scenario(spec.key))
        return records
