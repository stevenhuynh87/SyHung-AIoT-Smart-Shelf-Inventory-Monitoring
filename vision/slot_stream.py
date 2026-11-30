"""Live Camera Stream, Fallback Acquisition, Shelf Slot ROI Layout, and Per-Slot Vision Monitor.

Implements Milestone M1 (Agent Vision — Features F1–F4) on top of
`vision/detector_service.py`, `fusion/schemas.py`, and `fusion/metrics.py`
without modifying any pre-existing repository files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import cv2
import numpy as np

from fusion.metrics import compute_iou
from fusion.schemas import DetectionBox, VisionEstimate, utc_now_iso
from vision.detector_service import ShelfVisionDetector


SourceType = Literal["camera", "rtsp", "video", "image_dir"]
RequestedSourceType = Literal["auto", "camera", "rtsp", "video", "image_dir"]

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg"}
)
_VALID_REQUESTED_SOURCE_TYPES: frozenset[str] = frozenset(
    {"auto", "camera", "rtsp", "video", "image_dir"}
)


def _natural_sort_key(text: str) -> list[int | str]:
    """Natural alphanumeric sort key matching `vision/eval_yolov8n_baseline.py`."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _is_foreign_box(box: DetectionBox) -> bool:
    """Return True when a detection box represents a foreign object."""
    return int(box.class_id) == 1 or "foreign" in str(box.class_name).strip().lower()


def _resolve_source_type(
    source: int | str | Path,
    requested_type: RequestedSourceType = "auto",
) -> SourceType:
    """Resolve `source` and `requested_type` into a concrete `SourceType`."""
    if requested_type not in _VALID_REQUESTED_SOURCE_TYPES:
        raise ValueError(
            f"Unsupported source_type '{requested_type}'. "
            f"Expected one of {sorted(_VALID_REQUESTED_SOURCE_TYPES)}."
        )
    if isinstance(source, bool) or not isinstance(source, (int, str, Path)):
        raise ValueError(f"Unsupported frame source type: {type(source).__name__}.")
    if isinstance(source, str) and not source.strip():
        raise ValueError("Frame source string cannot be empty or whitespace-only.")
    if requested_type != "auto":
        return requested_type

    if isinstance(source, int):
        return "camera"
    if isinstance(source, str) and source.strip().isdigit():
        return "camera"

    raw = str(source).strip()
    low = raw.lower()
    if low.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "rtsp"

    path = Path(source)
    if path.is_dir():
        return "image_dir"
    if path.is_file():
        return "video"

    if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
        return "video"
    if path.suffix == "":
        return "image_dir"
    return "video"


@dataclass(frozen=True)
class FramePacket:
    """Single BGR frame acquired from a live stream, video file, or image directory."""

    frame_bgr: np.ndarray
    frame_index: int
    source_type: SourceType
    source_uri: str
    is_fallback: bool
    timestamp: str = field(default_factory=utc_now_iso)


class FrameSource:
    """Fault-tolerant frame acquisition with ordered live-to-fallback switching.

    Supports:
    - Live webcam index (`int` or digit `str`)
    - RTSP / HTTP stream URLs
    - Video files (`.mp4`, `.avi`, etc.) with optional `loop=True`
    - Non-recursive naturally-sorted image directories (`.jpg`, `.jpeg`, `.png`, `.bmp`)
    """

    def __init__(
        self,
        source: int | str | Path,
        source_type: RequestedSourceType = "auto",
        fallbacks: Sequence[int | str | Path] = (),
        loop: bool = False,
        max_consecutive_failures: int = 3,
        capture_factory: Callable[[int | str], Any] | None = None,
    ) -> None:
        if source_type not in _VALID_REQUESTED_SOURCE_TYPES:
            raise ValueError(
                f"Unsupported source_type '{source_type}'. "
                f"Expected one of {sorted(_VALID_REQUESTED_SOURCE_TYPES)}."
            )
        if isinstance(max_consecutive_failures, bool) or int(max_consecutive_failures) < 1:
            raise ValueError("max_consecutive_failures must be an integer >= 1.")

        if isinstance(fallbacks, (str, bytes, Path)):
            fallback_items: list[int | str | Path] = [fallbacks]
        else:
            fallback_items = list(fallbacks)

        self._candidates: list[tuple[int | str | Path, RequestedSourceType]] = [
            (source, source_type),
            *((fb, "auto") for fb in fallback_items),
        ]
        self.source = source
        self.requested_source_type: RequestedSourceType = source_type
        self.fallbacks = tuple(fallback_items)
        self.loop = bool(loop)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self._capture_factory = capture_factory

        self._is_open: bool = False
        self._has_been_closed: bool = False
        self._active_idx: int = -1
        self._active_type: SourceType | None = None
        self._active_uri: str | None = None
        self._cap: Any = None
        self._image_paths: list[Path] = []
        self._image_cursor: int = 0
        self._video_frames_read: int = 0
        self._consecutive_failures: int = 0
        self._frame_counter: int = 0

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def has_been_closed(self) -> bool:
        return self._has_been_closed

    @property
    def active_source_type(self) -> SourceType | None:
        return self._active_type if self._is_open else None

    @property
    def active_source_uri(self) -> str | None:
        return self._active_uri if self._is_open else None

    @property
    def is_fallback_active(self) -> bool:
        return bool(self._is_open and self._active_idx > 0)

    def _release_active_handle(self) -> None:
        if self._cap is not None:
            release_fn = getattr(self._cap, "release", None)
            if callable(release_fn):
                try:
                    release_fn()
                except Exception:
                    pass
        self._cap = None
        self._image_paths = []
        self._image_cursor = 0
        self._video_frames_read = 0
        self._consecutive_failures = 0

    def _open_candidate_from(self, start_idx: int) -> bool:
        for idx in range(start_idx, len(self._candidates)):
            cand_src, cand_req_type = self._candidates[idx]
            if isinstance(cand_src, bool) or not isinstance(cand_src, (int, str, Path)):
                continue
            if isinstance(cand_src, str) and not cand_src.strip():
                continue
            try:
                resolved_type = _resolve_source_type(cand_src, cand_req_type)
            except ValueError:
                continue

            if resolved_type == "image_dir":
                dir_path = Path(cand_src)
                if not dir_path.is_dir():
                    continue
                images = sorted(
                    (
                        child
                        for child in dir_path.iterdir()
                        if child.is_file() and child.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                    ),
                    key=lambda p: (_natural_sort_key(p.name), p.name),
                )
                if not images:
                    continue
                self._release_active_handle()
                self._image_paths = images
                self._image_cursor = 0
                self._active_idx = idx
                self._active_type = "image_dir"
                self._active_uri = str(dir_path)
                self._is_open = True
                return True

            if resolved_type == "camera":
                if isinstance(cand_src, bool):
                    continue
                try:
                    cap_arg: int | str = int(str(cand_src).strip())
                except (TypeError, ValueError):
                    continue
            elif resolved_type == "video":
                if self._capture_factory is None and not Path(cand_src).is_file():
                    continue
                cap_arg = str(cand_src)
            else:  # "rtsp"
                cap_arg = str(cand_src).strip()

            factory = self._capture_factory if self._capture_factory is not None else cv2.VideoCapture
            try:
                cap = factory(cap_arg)
            except Exception:
                continue

            if cap is None:
                continue
            is_opened_fn = getattr(cap, "isOpened", None)
            if callable(is_opened_fn):
                try:
                    opened = bool(is_opened_fn())
                except Exception:
                    opened = False
            else:
                opened = True
            if not opened:
                release_fn = getattr(cap, "release", None)
                if callable(release_fn):
                    try:
                        release_fn()
                    except Exception:
                        pass
                continue

            self._release_active_handle()
            self._cap = cap
            self._active_idx = idx
            self._active_type = resolved_type
            self._active_uri = str(cand_src)
            self._is_open = True
            return True

        return False

    def _advance_to_next_source(self) -> bool:
        next_idx = self._active_idx + 1
        self._release_active_handle()
        if next_idx < len(self._candidates) and self._open_candidate_from(next_idx):
            return True
        self.close()
        return False

    def open(self) -> bool:
        """Open the primary source, or the first working fallback source."""
        self.close()
        self._has_been_closed = False
        self._frame_counter = 0
        if self._open_candidate_from(0):
            return True
        self._is_open = False
        return False

    def close(self) -> None:
        """Release the active capture handle and mark the source closed."""
        self._release_active_handle()
        self._is_open = False
        self._has_been_closed = True
        self._active_idx = -1
        self._active_type = None
        self._active_uri = None

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _next_frame_index(self) -> int:
        idx = self._frame_counter
        self._frame_counter += 1
        return idx

    def read(self) -> FramePacket | None:
        """Read the next `FramePacket`, handling transient errors, looping, and fallbacks."""
        if not self._is_open or self._active_type is None:
            return None

        if self._active_type == "image_dir":
            attempts = 0
            total_images = len(self._image_paths)
            while self._is_open and total_images > 0:
                if self._image_cursor >= total_images:
                    if self.loop:
                        if attempts >= total_images:
                            break
                        self._image_cursor = 0
                    else:
                        if self._advance_to_next_source():
                            return self.read()
                        return None

                img_path = self._image_paths[self._image_cursor]
                self._image_cursor += 1
                attempts += 1

                try:
                    frame = cv2.imread(str(img_path))
                except Exception:
                    frame = None
                if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
                    self._consecutive_failures = 0
                    return FramePacket(
                        frame_bgr=frame,
                        frame_index=self._next_frame_index(),
                        source_type="image_dir",
                        source_uri=str(img_path),
                        is_fallback=(self._active_idx > 0),
                        timestamp=utc_now_iso(),
                    )

                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    if self._advance_to_next_source():
                        return self.read()
                    return None

            if self._advance_to_next_source():
                return self.read()
            return None

        # Capture-based source: "camera", "rtsp", or "video"
        if self._cap is None:
            self.close()
            return None

        try:
            ok, frame = self._cap.read()
        except Exception:
            ok, frame = False, None
        valid = bool(ok) and frame is not None and isinstance(frame, np.ndarray) and frame.size > 0

        if not valid and self._active_type == "video" and self.loop and self._video_frames_read > 0:
            set_fn = getattr(self._cap, "set", None)
            if callable(set_fn):
                try:
                    set_fn(cv2.CAP_PROP_POS_FRAMES, 0)
                except Exception:
                    pass
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None
            valid = (
                bool(ok)
                and frame is not None
                and isinstance(frame, np.ndarray)
                and frame.size > 0
            )

        if valid:
            self._consecutive_failures = 0
            if self._active_type == "video":
                self._video_frames_read += 1
            return FramePacket(
                frame_bgr=frame,
                frame_index=self._next_frame_index(),
                source_type=self._active_type,
                source_uri=self._active_uri or "",
                is_fallback=(self._active_idx > 0),
                timestamp=utc_now_iso(),
            )

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.max_consecutive_failures:
            if self._advance_to_next_source():
                return self.read()
            return None
        return None


@dataclass(frozen=True)
class ShelfSlot:
    """Normalized `[0, 1]` ROI definition for a single smart-shelf slot."""

    slot_id: str
    roi_norm: tuple[float, float, float, float]
    sku: str = "product"
    expected_unit_weight_g: float = 350.0
    shelf_id: str = "shelf_01"

    def __post_init__(self) -> None:
        slot_id = str(self.slot_id).strip()
        if not slot_id:
            raise ValueError("slot_id must be a non-empty string.")
        shelf_id = str(self.shelf_id).strip()
        if not shelf_id:
            raise ValueError("shelf_id must be a non-empty string.")
        sku = str(self.sku).strip() or "product"

        if len(self.roi_norm) != 4:
            raise ValueError("roi_norm must have exactly 4 coordinates (x1, y1, x2, y2).")
        coords = tuple(float(v) for v in self.roi_norm)
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("roi_norm coordinates must be finite numbers.")
        x1, y1, x2, y2 = coords
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                f"roi_norm must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0; got {coords}."
            )

        if isinstance(self.expected_unit_weight_g, bool):
            raise ValueError("expected_unit_weight_g must be a positive number.")
        unit_w = float(self.expected_unit_weight_g)
        if not math.isfinite(unit_w) or unit_w <= 0.0:
            raise ValueError("expected_unit_weight_g must be finite and > 0.0.")

        object.__setattr__(self, "slot_id", slot_id)
        object.__setattr__(self, "shelf_id", shelf_id)
        object.__setattr__(self, "sku", sku)
        object.__setattr__(self, "roi_norm", coords)
        object.__setattr__(self, "expected_unit_weight_g", unit_w)

    def to_pixel_roi(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        """Convert normalized ROI coordinates to clamped pixel `(x1, y1, x2, y2)` bounds."""
        w = int(frame_width)
        h = int(frame_height)
        if w <= 0 or h <= 0:
            return (0, 0, 0, 0)

        x1, y1, x2, y2 = self.roi_norm
        x1_px = max(0, min(w - 1, int(round(x1 * w))))
        y1_px = max(0, min(h - 1, int(round(y1 * h))))
        x2_px = max(x1_px + 1, min(w, int(round(x2 * w))))
        y2_px = max(y1_px + 1, min(h, int(round(y2 * h))))
        return (x1_px, y1_px, x2_px, y2_px)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "roi_norm": list(self.roi_norm),
            "sku": self.sku,
            "expected_unit_weight_g": self.expected_unit_weight_g,
            "shelf_id": self.shelf_id,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        default_shelf_id: str = "shelf_01",
    ) -> ShelfSlot:
        raw_roi = data["roi_norm"]
        if len(raw_roi) != 4:
            raise ValueError("roi_norm must have 4 elements.")
        roi_tuple = (
            float(raw_roi[0]),
            float(raw_roi[1]),
            float(raw_roi[2]),
            float(raw_roi[3]),
        )
        raw_weight = data.get("expected_unit_weight_g", 350.0)
        if isinstance(raw_weight, bool):
            raise ValueError("expected_unit_weight_g must be a positive number.")
        return cls(
            slot_id=str(data["slot_id"]),
            roi_norm=roi_tuple,
            sku=str(data.get("sku", "product")),
            expected_unit_weight_g=float(raw_weight),
            shelf_id=str(data.get("shelf_id", default_shelf_id)),
        )


@dataclass(frozen=True)
class ShelfSlotLayout:
    """Ordered collection of non-empty shelf slot ROIs for a single shelf."""

    shelf_id: str
    slots: tuple[ShelfSlot, ...]

    def __post_init__(self) -> None:
        shelf_id = str(self.shelf_id).strip()
        if not shelf_id:
            raise ValueError("shelf_id must be a non-empty string.")
        slots = tuple(self.slots)
        if not slots:
            raise ValueError("ShelfSlotLayout requires at least one ShelfSlot.")
        seen_ids: set[str] = set()
        for slot in slots:
            if not isinstance(slot, ShelfSlot):
                raise TypeError("All entries in slots must be ShelfSlot instances.")
            if slot.slot_id in seen_ids:
                raise ValueError(f"Duplicate slot_id '{slot.slot_id}' in ShelfSlotLayout.")
            seen_ids.add(slot.slot_id)
        object.__setattr__(self, "shelf_id", shelf_id)
        object.__setattr__(self, "slots", slots)

    @classmethod
    def horizontal_grid(
        cls,
        shelf_id: str = "shelf_01",
        num_slots: int = 3,
        slot_prefix: str = "slot",
        skus: Sequence[str] | str | None = None,
        expected_unit_weight_g: float | Sequence[float] = 350.0,
    ) -> ShelfSlotLayout:
        """Partition the shelf width `[0, 1]` evenly into `num_slots` horizontal slots."""
        if isinstance(num_slots, bool) or int(num_slots) < 1:
            raise ValueError("num_slots must be an integer >= 1.")
        n = int(num_slots)
        prefix = str(slot_prefix).strip()
        if not prefix:
            raise ValueError("slot_prefix must be a non-empty string.")

        if skus is None:
            sku_list = ["product"] * n
        elif isinstance(skus, (str, bytes)):
            sku_list = [str(skus)] * n
        else:
            sku_list = [str(item) for item in skus]
            if len(sku_list) != n:
                raise ValueError(
                    f"Length of skus ({len(sku_list)}) must match num_slots ({n})."
                )

        if isinstance(expected_unit_weight_g, (int, float)) and not isinstance(
            expected_unit_weight_g, bool
        ):
            w_val = float(expected_unit_weight_g)
            if not math.isfinite(w_val) or w_val <= 0.0:
                raise ValueError("expected_unit_weight_g must be finite and > 0.0.")
            weight_list = [w_val] * n
        elif isinstance(expected_unit_weight_g, (str, bytes)):
            raise ValueError("expected_unit_weight_g must be a number or sequence of numbers.")
        else:
            weight_list = []
            for raw_w in expected_unit_weight_g:
                if isinstance(raw_w, bool):
                    raise ValueError("expected_unit_weight_g entries cannot be booleans.")
                val = float(raw_w)
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError("Each expected_unit_weight_g entry must be finite and > 0.0.")
                weight_list.append(val)
            if len(weight_list) != n:
                raise ValueError(
                    f"Length of expected_unit_weight_g ({len(weight_list)}) must match num_slots ({n})."
                )

        slots: list[ShelfSlot] = []
        for idx in range(n):
            x1 = 0.0 if idx == 0 else idx / n
            x2 = 1.0 if idx == n - 1 else (idx + 1) / n
            slots.append(
                ShelfSlot(
                    slot_id=f"{prefix}_{idx + 1:02d}",
                    roi_norm=(x1, 0.0, x2, 1.0),
                    sku=sku_list[idx],
                    expected_unit_weight_g=weight_list[idx],
                    shelf_id=shelf_id,
                )
            )
        return cls(shelf_id=shelf_id, slots=tuple(slots))

    def to_dict(self) -> dict[str, Any]:
        return {
            "shelf_id": self.shelf_id,
            "slots": [slot.to_dict() for slot in self.slots],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShelfSlotLayout:
        shelf_id = str(data.get("shelf_id", "shelf_01"))
        raw_slots = data.get("slots")
        if not raw_slots:
            raise ValueError("ShelfSlotLayout dictionary must contain a non-empty 'slots' list.")
        slots = tuple(
            item
            if isinstance(item, ShelfSlot)
            else ShelfSlot.from_dict(item, default_shelf_id=shelf_id)
            for item in raw_slots
        )
        return cls(shelf_id=shelf_id, slots=slots)


@dataclass(frozen=True)
class SlotVisionObservation:
    """Per-slot detection count, confidence score in `[0.0, 1.0]`, and assigned boxes."""

    slot_id: str
    sku: str
    product_count: int
    foreign_object_count: int
    confidence: float
    boxes: tuple[DetectionBox, ...]
    roi_px: tuple[int, int, int, int]
    is_empty: bool
    camera_online: bool = True

    @property
    def count(self) -> int:
        """Alias for `product_count` supporting M2 `SlotVisionInput` duck-typing."""
        return self.product_count

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["boxes"] = [b.to_dict() for b in self.boxes]
        payload["roi_px"] = list(self.roi_px)
        return payload


@dataclass(frozen=True)
class FrameSlotAnalysis:
    """Full frame-level and per-slot vision analysis output for M2/M3 consumption."""

    shelf_id: str
    frame_index: int
    frame_width: int
    frame_height: int
    source_type: str
    source_uri: str | None
    is_fallback: bool
    camera_online: bool
    tier: int
    slots: tuple[SlotVisionObservation, ...]
    vision_estimate: VisionEstimate
    timestamp: str = field(default_factory=utc_now_iso)

    def to_slot_vision_estimates(self) -> dict[str, VisionEstimate]:
        """Convert each `SlotVisionObservation` into a keyed `VisionEstimate`."""
        img_path = (
            self.vision_estimate.image_path
            if self.vision_estimate.image_path is not None
            else self.source_uri
        )
        return {
            slot.slot_id: VisionEstimate(
                shelf_id=f"{self.shelf_id}:{slot.slot_id}",
                count=slot.product_count,
                mean_conf=slot.confidence,
                foreign_object_count=slot.foreign_object_count,
                tier=self.tier,
                latency_ms=self.vision_estimate.latency_ms,
                boxes=slot.boxes,
                image_path=img_path,
                camera_online=slot.camera_online,
                timestamp=self.timestamp,
            )
            for slot in self.slots
        }


class SlotStreamMonitor:
    """Stateful monitor combining `FrameSource`, `ShelfSlotLayout`, and `ShelfVisionDetector`."""

    def __init__(
        self,
        layout: ShelfSlotLayout | None = None,
        detector: Any | None = None,
        predict_fn: Callable[[np.ndarray, int], VisionEstimate] | None = None,
        frame_source: FrameSource | None = None,
        frame_stride: int = 1,
        empty_base_conf: float = 0.90,
    ) -> None:
        if isinstance(frame_stride, bool) or int(frame_stride) < 1:
            raise ValueError("frame_stride must be an integer >= 1.")
        if isinstance(empty_base_conf, bool):
            raise ValueError("empty_base_conf must be a finite float in [0.0, 1.0].")
        empty_conf = float(empty_base_conf)
        if not math.isfinite(empty_conf) or not (0.0 <= empty_conf <= 1.0):
            raise ValueError("empty_base_conf must be finite and in [0.0, 1.0].")

        self.layout: ShelfSlotLayout = (
            layout if layout is not None else ShelfSlotLayout.horizontal_grid()
        )
        self._detector = detector
        self._predict_fn = predict_fn
        self.frame_source = frame_source
        self.frame_stride = int(frame_stride)
        self.empty_base_conf = empty_conf

        self._stream_reads: int = 0
        self._stream_open_attempted: bool = False

    def _run_detector(self, frame_bgr: np.ndarray, tier: int) -> VisionEstimate:
        if self._predict_fn is not None:
            return self._predict_fn(frame_bgr, int(tier))

        if self._detector is None:
            self._detector = ShelfVisionDetector(
                shelf_id=self.layout.shelf_id,
                lazy_load=True,
            )

        if int(tier) == 2 and hasattr(self._detector, "predict_tier2"):
            return self._detector.predict_tier2(frame_bgr)
        return self._detector.predict_tier1(frame_bgr)

    def _assign_boxes_to_slots(
        self,
        boxes: Sequence[DetectionBox],
        roi_px_list: Sequence[tuple[int, int, int, int]],
    ) -> list[list[DetectionBox]]:
        per_slot: list[list[DetectionBox]] = [[] for _ in roi_px_list]
        if not boxes or not roi_px_list:
            return per_slot

        for box in boxes:
            cx = 0.5 * (float(box.x1) + float(box.x2))
            cy = 0.5 * (float(box.y1) + float(box.y2))
            box_xyxy = (float(box.x1), float(box.y1), float(box.x2), float(box.y2))

            center_matches = [
                idx
                for idx, (sx1, sy1, sx2, sy2) in enumerate(roi_px_list)
                if sx1 <= cx <= sx2 and sy1 <= cy <= sy2
            ]

            if len(center_matches) == 1:
                per_slot[center_matches[0]].append(box)
            elif len(center_matches) > 1:
                ious = {
                    idx: compute_iou(box_xyxy, roi_px_list[idx], box_format="xyxy")
                    for idx in center_matches
                }
                best_idx = max(center_matches, key=lambda idx: (round(ious[idx], 12), -idx))
                per_slot[best_idx].append(box)
            else:
                ious_all = [
                    compute_iou(box_xyxy, roi_px, box_format="xyxy")
                    for roi_px in roi_px_list
                ]
                best_idx = max(
                    range(len(roi_px_list)),
                    key=lambda idx: (round(ious_all[idx], 12), -idx),
                )
                if ious_all[best_idx] > 0.0:
                    per_slot[best_idx].append(box)

        return per_slot

    def _compute_slot_confidence(
        self,
        product_boxes: Sequence[DetectionBox],
        foreign_object_count: int,
        camera_online: bool,
    ) -> float:
        if not camera_online:
            return 0.0

        base_empty = float(self.empty_base_conf)
        if not math.isfinite(base_empty):
            base_empty = 0.0
        else:
            base_empty = float(np.clip(base_empty, 0.0, 1.0))

        if product_boxes:
            sanitized_confs: list[float] = []
            for b in product_boxes:
                try:
                    c = float(b.confidence)
                except (TypeError, ValueError):
                    c = 0.0
                sanitized_confs.append(
                    0.0 if not math.isfinite(c) else float(np.clip(c, 0.0, 1.0))
                )
            mean_prod_conf = float(np.mean(sanitized_confs))
            if foreign_object_count > 0:
                foreign_factor = max(0.50, 1.0 - 0.10 * foreign_object_count)
                raw_conf = mean_prod_conf * foreign_factor
            else:
                raw_conf = mean_prod_conf
        else:
            if foreign_object_count > 0:
                foreign_factor = max(0.30, 1.0 - 0.20 * foreign_object_count)
                raw_conf = base_empty * foreign_factor
            else:
                raw_conf = base_empty

        if not math.isfinite(raw_conf):
            return 0.0
        return round(float(np.clip(raw_conf, 0.0, 1.0)), 4)

    def process_frame(
        self,
        frame_bgr: np.ndarray | None,
        tier: int = 1,
        frame_index: int = 0,
        source_type: str = "image_dir",
        source_uri: str | None = None,
        is_fallback: bool = False,
    ) -> FrameSlotAnalysis:
        """Analyze a single BGR frame (or `None` when offline) into per-slot observations."""
        ts = utc_now_iso()
        is_valid_frame = (
            frame_bgr is not None
            and isinstance(frame_bgr, np.ndarray)
            and frame_bgr.size > 0
            and frame_bgr.ndim >= 2
            and frame_bgr.shape[0] > 0
            and frame_bgr.shape[1] > 0
        )

        if not is_valid_frame:
            offline_estimate = VisionEstimate(
                shelf_id=self.layout.shelf_id,
                count=0,
                mean_conf=0.0,
                foreign_object_count=0,
                tier=int(tier),
                latency_ms=0.0,
                boxes=(),
                image_path=source_uri,
                camera_online=False,
                timestamp=ts,
            )
            offline_slots = tuple(
                SlotVisionObservation(
                    slot_id=slot.slot_id,
                    sku=slot.sku,
                    product_count=0,
                    foreign_object_count=0,
                    confidence=0.0,
                    boxes=(),
                    roi_px=(0, 0, 0, 0),
                    is_empty=True,
                    camera_online=False,
                )
                for slot in self.layout.slots
            )
            return FrameSlotAnalysis(
                shelf_id=self.layout.shelf_id,
                frame_index=int(frame_index),
                frame_width=0,
                frame_height=0,
                source_type=str(source_type),
                source_uri=source_uri,
                is_fallback=bool(is_fallback),
                camera_online=False,
                tier=int(tier),
                slots=offline_slots,
                vision_estimate=offline_estimate,
                timestamp=ts,
            )

        assert frame_bgr is not None
        frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        raw_est = self._run_detector(frame_bgr, int(tier))
        normalized_est = replace(
            raw_est,
            shelf_id=self.layout.shelf_id,
            tier=int(tier),
            image_path=raw_est.image_path if raw_est.image_path is not None else source_uri,
        )
        camera_online = bool(normalized_est.camera_online)

        roi_px_list = [slot.to_pixel_roi(frame_w, frame_h) for slot in self.layout.slots]
        if camera_online:
            assigned = self._assign_boxes_to_slots(normalized_est.boxes, roi_px_list)
        else:
            assigned = [[] for _ in roi_px_list]

        slot_observations: list[SlotVisionObservation] = []
        for slot, roi_px, slot_boxes in zip(self.layout.slots, roi_px_list, assigned):
            product_boxes = [b for b in slot_boxes if not _is_foreign_box(b)]
            foreign_boxes = [b for b in slot_boxes if _is_foreign_box(b)]
            prod_count = len(product_boxes)
            foreign_count = len(foreign_boxes)
            slot_conf = self._compute_slot_confidence(
                product_boxes=product_boxes,
                foreign_object_count=foreign_count,
                camera_online=camera_online,
            )
            slot_observations.append(
                SlotVisionObservation(
                    slot_id=slot.slot_id,
                    sku=slot.sku,
                    product_count=prod_count,
                    foreign_object_count=foreign_count,
                    confidence=slot_conf,
                    boxes=tuple(slot_boxes),
                    roi_px=roi_px if camera_online else (0, 0, 0, 0),
                    is_empty=(prod_count == 0),
                    camera_online=camera_online,
                )
            )

        return FrameSlotAnalysis(
            shelf_id=self.layout.shelf_id,
            frame_index=int(frame_index),
            frame_width=frame_w,
            frame_height=frame_h,
            source_type=str(source_type),
            source_uri=source_uri,
            is_fallback=bool(is_fallback),
            camera_online=camera_online,
            tier=int(tier),
            slots=tuple(slot_observations),
            vision_estimate=normalized_est,
            timestamp=normalized_est.timestamp or ts,
        )

    def step_stream(self, tier: int = 1) -> FrameSlotAnalysis | None:
        """Read from `frame_source` respecting `frame_stride` and return the next analysis."""
        if self.frame_source is None:
            raise ValueError("frame_source is required for streaming.")

        if not self._stream_open_attempted:
            self._stream_open_attempted = True
            if (
                not self.frame_source.is_open
                and not getattr(self.frame_source, "_has_been_closed", False)
                and not getattr(self.frame_source, "has_been_closed", False)
            ):
                self.frame_source.open()

        while self.frame_source.is_open:
            packet = self.frame_source.read()
            if packet is None:
                return None

            read_idx = self._stream_reads
            self._stream_reads += 1
            if read_idx % self.frame_stride == 0:
                return self.process_frame(
                    packet.frame_bgr,
                    tier=tier,
                    frame_index=packet.frame_index,
                    source_type=packet.source_type,
                    source_uri=packet.source_uri,
                    is_fallback=packet.is_fallback,
                )

        return None

    def iter_stream(
        self,
        max_frames: int | None = None,
        tier: int = 1,
    ) -> Iterator[FrameSlotAnalysis]:
        """Yield `FrameSlotAnalysis` objects across the configured `frame_source`."""
        if self.frame_source is None:
            raise ValueError("frame_source is required for streaming.")
        if max_frames is not None and max_frames <= 0:
            return

        if not self._stream_open_attempted:
            self._stream_open_attempted = True
            if (
                not self.frame_source.is_open
                and not getattr(self.frame_source, "_has_been_closed", False)
                and not getattr(self.frame_source, "has_been_closed", False)
            ):
                self.frame_source.open()

        yielded = 0
        while self.frame_source.is_open:
            analysis = self.step_stream(tier=tier)
            if analysis is None:
                if self.frame_source.is_open:
                    continue
                break
            yield analysis
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break

    def annotate_slots(
        self,
        frame_bgr: np.ndarray | None,
        analysis: FrameSlotAnalysis,
        conflict_slots: set[str] | frozenset[str] = frozenset(),
    ) -> np.ndarray:
        """Render slot ROIs, detection boxes, conflict highlights, and HUD as RGB `uint8`."""
        conflict_set = set(conflict_slots)
        is_placeholder = (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim < 2
            or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0
        )

        if is_placeholder:
            canvas_h = analysis.frame_height if analysis.frame_height > 0 else 380
            canvas_w = analysis.frame_width if analysis.frame_width > 0 else 640
            bgr = np.full((max(canvas_h, 380), max(canvas_w, 640), 3), 28, dtype=np.uint8)
        else:
            assert frame_bgr is not None
            bgr = frame_bgr.copy()
            if bgr.dtype != np.uint8:
                if np.issubdtype(bgr.dtype, np.floating):
                    bgr = np.nan_to_num(bgr, nan=0.0, posinf=255.0, neginf=0.0)
                bgr = np.clip(bgr, 0, 255).astype(np.uint8)
            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            elif bgr.ndim == 3 and bgr.shape[2] == 4:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            elif bgr.ndim == 3 and bgr.shape[2] == 1:
                bgr = cv2.cvtColor(bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
            elif bgr.ndim == 3 and bgr.shape[2] != 3:
                if bgr.shape[2] > 3:
                    bgr = np.ascontiguousarray(bgr[:, :, :3])
                else:
                    bgr = cv2.cvtColor(bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
            bgr = np.ascontiguousarray(bgr)

        h, w = bgr.shape[:2]
        scale = max(0.55, min(1.3, w / 720.0))
        base_thick = max(2, int(round(2 * scale)))
        banner_h = max(44, int(52 * scale))

        # Layer 1: Detection bounding boxes
        for box in analysis.vision_estimate.boxes:
            coords = (float(box.x1), float(box.y1), float(box.x2), float(box.y2))
            if not all(math.isfinite(v) for v in coords):
                continue
            pt1 = (int(round(coords[0])), int(round(coords[1])))
            pt2 = (int(round(coords[2])), int(round(coords[3])))
            is_foreign = _is_foreign_box(box)
            box_color = (36, 36, 235) if is_foreign else (46, 204, 113)
            cv2.rectangle(bgr, pt1, pt2, box_color, base_thick)

            raw_box_conf = float(box.confidence)
            disp_conf = (
                0.0 if not math.isfinite(raw_box_conf) else float(np.clip(raw_box_conf, 0.0, 1.0))
            )
            label = f"{box.class_name} {disp_conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50 * scale, 1)
            y_top = max(0, pt1[1] - th - 8)
            cv2.rectangle(bgr, (pt1[0], y_top), (pt1[0] + tw + 8, pt1[1]), box_color, -1)
            cv2.putText(
                bgr,
                label,
                (pt1[0] + 4, max(th, pt1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50 * scale,
                (255, 255, 255),
                max(1, int(round(scale))),
                cv2.LINE_AA,
            )

        # Layer 2: Per-slot ROI boundaries and status pills
        num_slots = max(1, len(analysis.slots))
        layout_slot_map = {s.slot_id: s for s in self.layout.slots}
        for idx, slot in enumerate(analysis.slots):
            sx1, sy1, sx2, sy2 = slot.roi_px
            if not (sx2 > sx1 and sy2 > sy1 and sx2 <= w and sy2 <= h):
                if slot.slot_id in layout_slot_map:
                    sx1, sy1, sx2, sy2 = layout_slot_map[slot.slot_id].to_pixel_roi(w, h)
                else:
                    sx1 = int(round((idx / num_slots) * w))
                    sx2 = int(round(((idx + 1) / num_slots) * w))
                    sy1 = banner_h + 8
                    sy2 = max(sy1 + 20, h - 8)

            in_conflict = slot.slot_id in conflict_set
            if in_conflict:
                border_color = (36, 36, 235)  # Red BGR
                border_thick = max(4, int(round(4 * scale)))
                tint_overlay = bgr.copy()
                cv2.rectangle(tint_overlay, (sx1, sy1), (sx2, sy2), (36, 36, 235), -1)
                cv2.addWeighted(tint_overlay, 0.18, bgr, 0.82, 0, bgr)
            elif not slot.camera_online or slot.is_empty:
                border_color = (160, 170, 180)
                border_thick = base_thick
            else:
                border_color = (204, 188, 26)
                border_thick = base_thick

            cv2.rectangle(bgr, (sx1, sy1), (sx2, sy2), border_color, border_thick)

            pill_text = f"{slot.slot_id} | cnt:{slot.product_count} | conf:{slot.confidence:.2f}"
            if in_conflict:
                pill_text += " [CONFLICT]"
            if slot.foreign_object_count > 0:
                pill_text += f" [FO:{slot.foreign_object_count}]"
            if not slot.camera_online:
                pill_text += " [OFFLINE]"
            elif slot.is_empty:
                pill_text += " [EMPTY]"

            font_scale = 0.48 * scale
            (ptw, pth), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            pill_x1 = max(0, min(w - ptw - 10, sx1 + 4))
            pill_y1 = max(banner_h + 4, sy1 + 4)
            pill_y2 = min(h - 2, pill_y1 + pth + 10)
            pill_x2 = min(w - 2, pill_x1 + ptw + 10)
            pill_bg = (36, 36, 235) if in_conflict else (24, 32, 44)
            cv2.rectangle(bgr, (pill_x1, pill_y1), (pill_x2, pill_y2), pill_bg, -1)
            cv2.putText(
                bgr,
                pill_text,
                (pill_x1 + 5, min(h - 4, pill_y1 + pth + 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(1, int(round(scale))),
                cv2.LINE_AA,
            )

        # Layer 3: Top HUD banner
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 32, 44), -1)
        cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0, bgr)

        hud_line = (
            f"Tier-{analysis.tier} | {analysis.shelf_id} | "
            f"Total: {analysis.vision_estimate.count} | Src: {analysis.source_type}"
        )
        if analysis.is_fallback:
            hud_line += " [FALLBACK]"
        if not analysis.camera_online:
            hud_line += " [CAMERA OFFLINE]"
        if conflict_set:
            hud_line += f" | CONFLICT: {','.join(sorted(conflict_set))}"

        cv2.putText(
            bgr,
            hud_line,
            (12, int(banner_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * scale,
            (240, 248, 255),
            max(1, int(round(1.5 * scale))),
            cv2.LINE_AA,
        )

        if is_placeholder or not analysis.camera_online:
            warn_text = "CAMERA OFFLINE / NO SIGNAL"
            warn_scale = 0.85 * scale
            (wtw, wth), _ = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, warn_scale, 2)
            wx = max(12, (w - wtw) // 2)
            wy = max(banner_h + wth + 12, (h + wth) // 2)
            cv2.putText(
                bgr,
                warn_text,
                (wx, wy),
                cv2.FONT_HERSHEY_SIMPLEX,
                warn_scale,
                (80, 120, 255),
                max(2, int(round(2 * scale))),
                cv2.LINE_AA,
            )

        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


__all__ = [
    "FramePacket",
    "FrameSource",
    "FrameSlotAnalysis",
    "ShelfSlot",
    "ShelfSlotLayout",
    "SlotStreamMonitor",
    "SlotVisionObservation",
]
