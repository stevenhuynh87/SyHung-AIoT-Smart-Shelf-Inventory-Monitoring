"""Unit tests for R1 Agent Vision — Live Camera Stream, Fallback & Per-Slot Confidence (`vision/slot_stream.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from fusion.schemas import DetectionBox, VisionEstimate
from vision.slot_stream import (
    FrameSource,
    ShelfSlotLayout,
    SlotStreamMonitor,
)


class _MockCapture:
    """Deterministic fake `cv2.VideoCapture` for offline webcam/RTSP/video testing."""

    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self._idx = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame.copy()

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self._idx = int(value)
            return True
        return False

    def release(self) -> None:
        self._opened = False


def test_frame_source_live_camera_rtsp_and_fallback_to_image_dir(tmp_path: Path) -> None:
    # Create a fallback image directory with 2 valid images
    img_dir = tmp_path / "shelf_imgs"
    img_dir.mkdir()
    for i in (2, 10):
        img = np.full((240, 360, 3), i * 10, dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"shelf_{i}.jpg"), img)

    def _failing_capture_factory(src: int | str) -> Any:
        # Both webcam 0 and RTSP stream fail to open -> must fall back to img_dir
        return _MockCapture([], opened=False)

    src = FrameSource(
        source=0,
        source_type="camera",
        fallbacks=("rtsp://192.168.1.50:554/live", img_dir),
        loop=True,
        capture_factory=_failing_capture_factory,
    )
    with src:
        assert src.is_open is True
        assert src.active_source_type == "image_dir"
        assert src.is_fallback_active is True

        p1 = src.read()
        p2 = src.read()
        p3 = src.read()  # loops back to first image
        assert p1 is not None and p2 is not None and p3 is not None
        assert Path(p1.source_uri).name == "shelf_2.jpg"
        assert Path(p2.source_uri).name == "shelf_10.jpg"
        assert Path(p3.source_uri).name == "shelf_2.jpg"


def test_frame_source_live_rtsp_stream_with_mock_capture() -> None:
    dummy_frame = np.zeros((300, 600, 3), dtype=np.uint8)
    src = FrameSource(
        source="rtsp://127.0.0.1:8554/shelf",
        source_type="auto",
        capture_factory=lambda uri: _MockCapture([dummy_frame, dummy_frame], opened=True),
    )
    assert src.open() is True
    assert src.active_source_type == "rtsp"
    assert src.is_fallback_active is False
    pkt = src.read()
    assert pkt is not None
    assert pkt.frame_bgr.shape == (300, 600, 3)
    src.close()
    assert src.is_open is False


def test_shelf_slot_layout_and_per_slot_confidence_bounds() -> None:
    layout = ShelfSlotLayout.horizontal_grid(
        shelf_id="shelf_01",
        num_slots=3,
        slot_prefix="slot",
        skus=["pepsi", "coca", "redbull"],
        expected_unit_weight_g=350.0,
    )
    assert len(layout.slots) == 3
    restored = ShelfSlotLayout.from_dict(layout.to_dict())
    assert restored == layout

    frame = np.zeros((400, 600, 3), dtype=np.uint8)

    # Slot 1 (x in [0, 200]): 2 products
    # Slot 2 (x in [200, 400]): empty
    # Slot 3 (x in [400, 600]): 1 product + 1 foreign object
    boxes = (
        DetectionBox(30, 100, 90, 280, 0.92, 0, "product"),
        DetectionBox(110, 100, 170, 280, 0.84, 0, "product"),
        DetectionBox(430, 100, 490, 280, 0.88, 0, "product"),
        DetectionBox(510, 150, 570, 290, 0.91, 1, "foreign_object"),
    )

    def _predict_fn(img: np.ndarray, tier: int) -> VisionEstimate:
        return VisionEstimate(
            shelf_id="shelf_01",
            count=3,
            mean_conf=0.88,
            foreign_object_count=1,
            tier=tier,
            latency_ms=15.0,
            boxes=boxes,
            camera_online=True,
        )

    monitor = SlotStreamMonitor(layout=layout, predict_fn=_predict_fn)
    analysis = monitor.process_frame(frame, tier=1)

    assert len(analysis.slots) == 3
    s1, s2, s3 = analysis.slots
    assert s1.product_count == 2 and s1.foreign_object_count == 0
    assert s2.product_count == 0 and s2.is_empty is True
    assert s3.product_count == 1 and s3.foreign_object_count == 1

    for slot_obs in analysis.slots:
        assert 0.0 <= slot_obs.confidence <= 1.0

    # Annotated RGB image check
    rgb = monitor.annotate_slots(frame, analysis, conflict_slots={"slot_3"})
    assert rgb.shape == (400, 600, 3)
    assert rgb.dtype == np.uint8
