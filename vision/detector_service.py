"""Two-Tier Vision Detector Service for AIoT Smart Shelf Inventory Monitoring.

Provides `ShelfVisionDetector` supporting:
- Tier-1 Fast Inference (`imgsz=640`, higher confidence threshold `conf=0.30`)
- Tier-2 High-Resolution Verification (`imgsz=960`, lower confidence threshold `conf=0.18`)
- Frame annotation (`annotate_frame`) drawing product & foreign-object bounding boxes
  and a Disagreement-Aware Fusion HUD overlay.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from fusion.schemas import DetectionBox, VisionEstimate


# Default COCO class IDs commonly corresponding to beverage cans / bottles / cups / vases
# when using an un-finetuned COCO `yolov8n.pt` checkpoint.
COCO_CONTAINER_CLASS_IDS = {39, 40, 41, 44, 46, 47, 65, 67, 73, 75}


class ShelfVisionDetector:
    """Two-tier YOLOv8 detector wrapper for smart shelf product counting."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        shelf_id: str = "shelf_01",
        tier1_imgsz: int = 640,
        tier1_conf: float = 0.30,
        tier2_imgsz: int = 960,
        tier2_conf: float = 0.18,
        iou_threshold: float = 0.65,
        max_det: int = 1000,
        lazy_load: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.shelf_id = shelf_id
        self.tier1_imgsz = int(tier1_imgsz)
        self.tier1_conf = float(tier1_conf)
        self.tier2_imgsz = int(tier2_imgsz)
        self.tier2_conf = float(tier2_conf)
        self.iou_threshold = float(iou_threshold)
        self.max_det = int(max_det)
        self._model: Any = None
        if not lazy_load:
            self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        return self._model

    def predict_tier1(self, image: str | Path | np.ndarray) -> VisionEstimate:
        """Run fast Tier-1 object detection (`tier=1`)."""
        return self._run_yolo(
            image=image,
            imgsz=self.tier1_imgsz,
            conf=self.tier1_conf,
            tier=1,
        )

    def predict_tier2(self, image: str | Path | np.ndarray) -> VisionEstimate:
        """Run high-resolution Tier-2 verification inference (`tier=2`)."""
        return self._run_yolo(
            image=image,
            imgsz=self.tier2_imgsz,
            conf=self.tier2_conf,
            tier=2,
        )

    def _run_yolo(
        self,
        image: str | Path | np.ndarray,
        imgsz: int,
        conf: float,
        tier: int,
    ) -> VisionEstimate:
        model = self._ensure_model()
        image_path_str = str(image) if isinstance(image, (str, Path)) else None

        t0 = time.perf_counter()
        results = model.predict(
            source=image,
            imgsz=imgsz,
            conf=conf,
            iou=self.iou_threshold,
            max_det=self.max_det,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        names: dict[int, str] = getattr(res, "names", None) or getattr(model, "names", {}) or {}
        is_custom_shelf_model = len(names) <= 3

        product_boxes: list[DetectionBox] = []
        foreign_boxes: list[DetectionBox] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for xyxy, c_val, cls_id in zip(xyxys, confs, clss):
                raw_name = str(names.get(int(cls_id), f"class_{int(cls_id)}")).lower()
                if is_custom_shelf_model:
                    is_foreign = int(cls_id) == 1 or "foreign" in raw_name
                else:
                    # On generic 80-class COCO weights, cell phone (67), book (73), scissors (76)
                    # are treated as foreign objects if present, while containers/all other boxes
                    # are treated as shelf products.
                    is_foreign = int(cls_id) in {67, 73, 76}

                norm_name = "foreign_object" if is_foreign else "product"
                norm_id = 1 if is_foreign else 0
                dbox = DetectionBox(
                    x1=round(float(xyxy[0]), 1),
                    y1=round(float(xyxy[1]), 1),
                    x2=round(float(xyxy[2]), 1),
                    y2=round(float(xyxy[3]), 1),
                    confidence=round(float(c_val), 4),
                    class_id=norm_id,
                    class_name=norm_name,
                )
                if is_foreign:
                    foreign_boxes.append(dbox)
                else:
                    product_boxes.append(dbox)

        mean_conf = (
            float(np.mean([b.confidence for b in product_boxes]))
            if product_boxes
            else 0.0
        )
        all_boxes = tuple(product_boxes + foreign_boxes)

        return VisionEstimate(
            shelf_id=self.shelf_id,
            count=len(product_boxes),
            mean_conf=round(mean_conf, 4),
            foreign_object_count=len(foreign_boxes),
            tier=int(tier),
            latency_ms=round(latency_ms, 2),
            boxes=all_boxes,
            image_path=image_path_str,
            camera_online=True,
        )

    @staticmethod
    def estimate_from_yolo_label_file(
        image_path: str | Path,
        label_path: str | Path,
        shelf_id: str = "shelf_01",
        tier: int = 1,
        simulated_conf: float = 0.86,
        drop_boxes: int = 0,
        inject_foreign_box: bool = False,
        latency_ms: float = 18.5,
    ) -> VisionEstimate:
        """Build a realistic `VisionEstimate` from an image and its YOLO `.txt` annotation.

        Used by the interactive hardware-free simulator to demonstrate Tier-1 occlusion
        (`drop_boxes=1`) and Tier-2 high-res recovery (`drop_boxes=0`) on the real
        annotated shelf photos in `data/labeling/`.
        """
        img_p = Path(image_path)
        lbl_p = Path(label_path)
        img = cv2.imread(str(img_p))
        if img is None:
            height, width = 640, 640
        else:
            height, width = img.shape[:2]

        product_boxes: list[DetectionBox] = []
        foreign_boxes: list[DetectionBox] = []

        if lbl_p.exists():
            lines = [
                ln.strip()
                for ln in lbl_p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            for idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                x1 = max(0.0, (xc - bw / 2.0) * width)
                y1 = max(0.0, (yc - bh / 2.0) * height)
                x2 = min(float(width), (xc + bw / 2.0) * width)
                y2 = min(float(height), (yc + bh / 2.0) * height)
                #Deterministic per-box confidence jitter around simulated_conf
                box_conf = float(np.clip(simulated_conf - 0.02 * (idx % 3), 0.15, 0.99))
                is_foreign = cls_id == 1
                dbox = DetectionBox(
                    x1=round(x1, 1),
                    y1=round(y1, 1),
                    x2=round(x2, 1),
                    y2=round(y2, 1),
                    confidence=round(box_conf, 4),
                    class_id=1 if is_foreign else 0,
                    class_name="foreign_object" if is_foreign else "product",
                )
                if is_foreign:
                    foreign_boxes.append(dbox)
                else:
                    product_boxes.append(dbox)

        if drop_boxes > 0 and len(product_boxes) > drop_boxes:
            product_boxes = product_boxes[:-drop_boxes]

        if inject_foreign_box:
            foreign_boxes.append(
                DetectionBox(
                    x1=round(width * 0.68, 1),
                    y1=round(height * 0.62, 1),
                    x2=round(width * 0.92, 1),
                    y2=round(height * 0.88, 1),
                    confidence=0.89,
                    class_id=1,
                    class_name="foreign_object",
                )
            )

        mean_conf = (
            float(np.mean([b.confidence for b in product_boxes]))
            if product_boxes
            else 0.0
        )
        return VisionEstimate(
            shelf_id=shelf_id,
            count=len(product_boxes),
            mean_conf=round(mean_conf, 4),
            foreign_object_count=len(foreign_boxes),
            tier=int(tier),
            latency_ms=round(float(latency_ms), 2),
            boxes=tuple(product_boxes + foreign_boxes),
            image_path=str(img_p),
            camera_online=True,
        )

    @staticmethod
    def annotate_frame(
        image: str | Path | np.ndarray,
        estimate: VisionEstimate,
        final_count: int | None = None,
        disagreement_text: str | None = None,
    ) -> np.ndarray:
        """Render bounding boxes and a diagnostic HUD onto an RGB image array."""
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            bgr = image.copy()

        h, w = bgr.shape[:2]
        scale = max(0.55, min(1.3, w / 720.0))
        thickness = max(2, int(round(2 * scale)))

        for box in estimate.boxes:
            pt1 = (int(round(box.x1)), int(round(box.y1)))
            pt2 = (int(round(box.x2)), int(round(box.y2)))
            is_foreign = box.class_id == 1 or box.class_name == "foreign_object"
            color = (36, 36, 235) if is_foreign else (46, 204, 113)  # BGR: Red vs Green
            cv2.rectangle(bgr, pt1, pt2, color, thickness)

            label = f"{box.class_name} {box.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, 1)
            y_top = max(0, pt1[1] - th - 8)
            cv2.rectangle(bgr, (pt1[0], y_top), (pt1[0] + tw + 8, pt1[1]), color, -1)
            cv2.putText(
                bgr,
                label,
                (pt1[0] + 4, max(th, pt1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * scale,
                (255, 255, 255),
                max(1, int(round(scale))),
                cv2.LINE_AA,
            )

        # Draw top HUD banner
        banner_h = max(44, int(52 * scale))
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 32, 44), -1)
        cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0, bgr)

        hud_line = (
            f"Tier-{estimate.tier} | Vision: {estimate.count} "
            f"(Conf: {estimate.mean_conf:.2f}) | {estimate.latency_ms:.1f}ms"
        )
        if final_count is not None:
            hud_line += f" | Final: {final_count}"
        if disagreement_text:
            hud_line += f" [{disagreement_text}]"

        cv2.putText(
            bgr,
            hud_line,
            (12, int(banner_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60 * scale,
            (240, 248, 255),
            max(1, int(round(1.5 * scale))),
            cv2.LINE_AA,
        )

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb
