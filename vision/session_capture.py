"""Sprint 05 (S05-C1): Automated Timestamped & Session-Based Camera Capture.

Supports:
1. Live webcam / USB camera (`--source 0`), RTSP/HTTP stream, video file, or image directory
   replay via :class:`vision.slot_stream.FrameSource` (with `capture_factory` injection).
2. Headless synthetic shelf generator (`--source synthetic`) covering scenarios A-F,
   lighting levels (`normal`, `low`, `harsh`, `uneven`), and occlusion levels
   (`none`, `low`, `medium`, `high`) for hardware-free verification.

All captured frames are saved unannotated (raw) inside session directories:

    <out_dir>/<session_id>/
        session_meta.json
        frames_manifest.csv
        frames/<session_id>_0001_<YYYYMMDDTHHMMSSmmmZ>.jpg
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from vision.labeling.labeling_utils import LIGHTING_LEVELS, OCCLUSION_LEVELS
from vision.slot_stream import FrameSource, RequestedSourceType


VALID_SCENARIOS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

MANIFEST_FIELDNAMES: list[str] = [
    "frame_idx",
    "timestamp_utc",
    "timestamp_epoch_ms",
    "file_name",
    "rel_path",
    "session_id",
    "scenario",
    "sku",
    "gt_count",
    "occlusion_level",
    "lighting_level",
    "width",
    "height",
    "mean_luma",
    "blur_laplacian_var",
    "sha256",
]


@dataclass(frozen=True)
class SessionCaptureConfig:
    """Configuration for a single timed session capture run."""

    session_id: str
    out_dir: Path = Path("data/raw/sessions")
    source: int | str | Path = "synthetic"
    source_type: RequestedSourceType | str = "auto"
    scenario: str = "A"
    sku: str = "COCA_CAN_330ML"
    gt_count: int | None = None
    occlusion_level: str = "none"
    lighting_level: str = "normal"
    lux_measured: float | None = None
    interval_s: float = 1.0
    max_frames: int | None = 10
    duration_s: float | None = None
    width: int | None = 1280
    height: int | None = 720
    resize_to_target: bool = False
    require_uniform_resolution: bool = True
    image_ext: str = ".jpg"
    jpeg_quality: int = 95
    overwrite: bool = False
    emit_synthetic_labels: bool = False
    seed: int = 42
    warmup_frames: int = 0
    rig_notes: str = ""

    def __post_init__(self) -> None:
        sid = str(self.session_id).strip()
        if not sid or ".." in sid or "/" in sid or "\\" in sid or not _SESSION_ID_RE.match(sid):
            raise ValueError(
                f"Invalid session_id {self.session_id!r}. "
                "Must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ without path separators."
            )
        scenario = str(self.scenario).strip().upper()
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario {self.scenario!r}; expected one of {VALID_SCENARIOS}.")
        occ = str(self.occlusion_level).strip().lower()
        if occ not in OCCLUSION_LEVELS:
            raise ValueError(f"Invalid occlusion_level {self.occlusion_level!r}; expected one of {OCCLUSION_LEVELS}.")
        lit = str(self.lighting_level).strip().lower()
        if lit not in LIGHTING_LEVELS:
            raise ValueError(f"Invalid lighting_level {self.lighting_level!r}; expected one of {LIGHTING_LEVELS}.")

        interval = float(self.interval_s)
        if not math.isfinite(interval) or interval < 0.0:
            raise ValueError(f"interval_s must be finite and >= 0.0; got {self.interval_s!r}.")

        if self.max_frames is not None and (isinstance(self.max_frames, bool) or int(self.max_frames) < 1):
            raise ValueError(f"max_frames must be >= 1 when specified; got {self.max_frames!r}.")
        if self.duration_s is not None:
            dur = float(self.duration_s)
            if not math.isfinite(dur) or dur <= 0.0:
                raise ValueError(f"duration_s must be finite and > 0.0; got {self.duration_s!r}.")
        if self.max_frames is None and self.duration_s is None:
            raise ValueError("Specify at least one stopping criterion: max_frames or duration_s.")

        if self.gt_count is not None and (isinstance(self.gt_count, bool) or int(self.gt_count) < 0):
            raise ValueError(f"gt_count must be >= 0 when specified; got {self.gt_count!r}.")

        if self.lux_measured is not None:
            if isinstance(self.lux_measured, bool):
                raise ValueError(f"lux_measured must be a non-negative finite number; got {self.lux_measured!r}.")
            lux = float(self.lux_measured)
            if not math.isfinite(lux) or lux < 0.0:
                raise ValueError(f"lux_measured must be a non-negative finite number; got {self.lux_measured!r}.")
            object.__setattr__(self, "lux_measured", lux)

        if isinstance(self.seed, bool) or int(self.seed) < 0:
            raise ValueError(f"seed must be a non-negative integer; got {self.seed!r}.")
        if isinstance(self.warmup_frames, bool) or int(self.warmup_frames) < 0:
            raise ValueError(f"warmup_frames must be a non-negative integer; got {self.warmup_frames!r}.")

        for dim_name, dim_val in (("width", self.width), ("height", self.height)):
            if dim_val is not None and (isinstance(dim_val, bool) or int(dim_val) < 16):
                raise ValueError(f"{dim_name} must be >= 16 when specified; got {dim_val!r}.")

        ext = str(self.image_ext).strip().lower()
        if not ext.startswith("."):
            ext = f".{ext}"
        if ext not in VALID_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image_ext {self.image_ext!r}; expected one of {sorted(VALID_IMAGE_EXTENSIONS)}.")

        if isinstance(self.jpeg_quality, bool) or not (1 <= int(self.jpeg_quality) <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100]; got {self.jpeg_quality!r}.")

        object.__setattr__(self, "session_id", sid)
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        object.__setattr__(self, "scenario", scenario)
        object.__setattr__(self, "sku", str(self.sku).strip() or "UNKNOWN_SKU")
        object.__setattr__(self, "occlusion_level", occ)
        object.__setattr__(self, "lighting_level", lit)
        object.__setattr__(self, "interval_s", interval)
        object.__setattr__(self, "max_frames", None if self.max_frames is None else int(self.max_frames))
        object.__setattr__(self, "duration_s", None if self.duration_s is None else float(self.duration_s))
        object.__setattr__(self, "gt_count", None if self.gt_count is None else int(self.gt_count))
        object.__setattr__(self, "width", None if self.width is None else int(self.width))
        object.__setattr__(self, "height", None if self.height is None else int(self.height))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "warmup_frames", int(self.warmup_frames))
        object.__setattr__(self, "image_ext", ext)
        object.__setattr__(self, "jpeg_quality", int(self.jpeg_quality))


@dataclass(frozen=True)
class CapturedFrameRecord:
    """Metadata record for a single saved frame."""

    frame_idx: int
    timestamp_utc: str
    timestamp_epoch_ms: int
    file_name: str
    rel_path: str
    session_id: str
    scenario: str
    sku: str
    gt_count: str
    occlusion_level: str
    lighting_level: str
    width: int
    height: int
    mean_luma: float
    blur_laplacian_var: float
    sha256: str


@dataclass(frozen=True)
class SessionCaptureResult:
    """Summary returned after a session capture completes."""

    session_id: str
    session_dir: Path
    frames_dir: Path
    manifest_csv: Path
    metadata_json: Path
    labels_dir: Path | None
    frame_count: int
    resolution: tuple[int, int]
    started_at_utc: str
    finished_at_utc: str
    records: tuple[CapturedFrameRecord, ...] = field(default_factory=tuple)


def format_utc_timestamps(epoch_ms: int) -> tuple[str, str]:
    """Return `(iso8601_utc, filesystem_safe_stamp)` from integer epoch milliseconds."""
    sec, ms = divmod(int(epoch_ms), 1000)
    dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    iso = f"{dt.strftime('%Y-%m-%dT%H:%M:%S')}.{ms:03d}Z"
    stamp = f"{dt.strftime('%Y%m%dT%H%M%S')}{ms:03d}Z"
    return iso, stamp


def compute_frame_quality_metrics(frame_bgr: np.ndarray) -> tuple[float, float]:
    """Compute `(mean_luma, blur_laplacian_var)` on a BGR or grayscale image."""
    gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return round(mean_luma, 3), round(lap_var, 3)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic_shelf_frame(
    width: int = 640,
    height: int = 480,
    scenario: str = "A",
    gt_count: int | None = None,
    occlusion_level: str = "none",
    lighting_level: str = "normal",
    frame_idx: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Generate a clean synthetic smart-shelf BGR image and optional YOLO boxes.

    Returns `(frame_bgr, yolo_boxes)` where each box is `(class_id, xc, yc, w, h)` normalized
    in `[0, 1]`. Class `0` = `product`, class `1` = `foreign_object`.
    """
    req_w = max(16, int(width))
    req_h = max(16, int(height))
    w = max(64, req_w)
    h = max(64, req_h)
    rng = np.random.default_rng(int(seed) + int(frame_idx) * 997)

    # Shelf background & lower deck
    canvas = np.full((h, w, 3), (218, 214, 208), dtype=np.uint8)
    shelf_y = int(round(h * 0.74))
    cv2.rectangle(canvas, (0, 0), (w, int(round(h * 0.12))), (170, 175, 180), -1)
    cv2.rectangle(canvas, (0, shelf_y), (w, h), (150, 130, 110), -1)
    cv2.line(canvas, (0, shelf_y), (w, shelf_y), (95, 80, 65), 2)

    default_counts = {"A": 3, "B": 5, "C": 3, "D": max(1, 4 - (frame_idx % 3)), "E": 2, "F": 3}
    count = default_counts.get(scenario.upper(), 3) if gt_count is None else int(gt_count)

    boxes: list[tuple[int, float, float, float, float]] = []
    # Draw products along shelf
    if count > 0:
        item_w = max(24, int(round(w * 0.11)))
        item_h = max(36, int(round(h * 0.34)))
        front_count = count
        back_count = 0
        if occlusion_level in {"medium", "high"} and count >= 2:
            front_count = max(1, (count + 1) // 2)
            back_count = count - front_count

        # Back row (partially or heavily occluded behind front row)
        for j in range(back_count):
            x_center = int(round(w * (0.20 + 0.60 * (j + 0.5) / max(1, back_count))))
            offset = int(round(item_w * (0.30 if occlusion_level == "medium" else 0.08)))
            bx1 = max(2, min(w - item_w - 2, x_center - item_w // 2 + offset))
            by1 = max(2, shelf_y - item_h - int(round(item_h * 0.14)))
            bx2 = bx1 + item_w
            by2 = by1 + item_h
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (40, 60, 190), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (25, 35, 110), 2)
            if occlusion_level != "high":
                boxes.append(
                    (
                        0,
                        round((bx1 + bx2) / (2.0 * w), 6),
                        round((by1 + by2) / (2.0 * h), 6),
                        round((bx2 - bx1) / float(w), 6),
                        round((by2 - by1) / float(h), 6),
                    )
                )

        # Front row
        for i in range(front_count):
            x_center = int(round(w * (0.20 + 0.60 * (i + 0.5) / max(1, front_count))))
            fx1 = max(2, min(w - item_w - 2, x_center - item_w // 2))
            fy1 = max(2, shelf_y - item_h)
            fx2 = fx1 + item_w
            fy2 = shelf_y
            color = (35, 50, 210) if i % 2 == 0 else (30, 145, 55)
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), color, -1)
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (20, 20, 20), 2)
            cv2.rectangle(canvas, (fx1 + 4, fy1 + item_h // 3), (fx2 - 4, fy1 + 2 * item_h // 3), (240, 240, 240), -1)
            boxes.append(
                (
                    0,
                    round((fx1 + fx2) / (2.0 * w), 6),
                    round((fy1 + fy2) / (2.0 * h), 6),
                    round((fx2 - fx1) / float(w), 6),
                    round((fy2 - fy1) / float(h), 6),
                )
            )

    # Scenario F: add a foreign object (class 1)
    if scenario.upper() == "F":
        ox1, oy1 = int(round(w * 0.78)), int(round(shelf_y - h * 0.14))
        ox2, oy2 = min(w - 4, ox1 + int(round(w * 0.14))), shelf_y
        cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (55, 55, 60), -1)
        cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (180, 180, 195), 2)
        boxes.append(
            (
                1,
                round((ox1 + ox2) / (2.0 * w), 6),
                round((oy1 + oy2) / (2.0 * h), 6),
                round((ox2 - ox1) / float(w), 6),
                round((oy2 - oy1) / float(h), 6),
            )
        )

    # Scenario E: transient hand contact near shelf edge
    if scenario.upper() == "E":
        cv2.ellipse(
            canvas,
            (int(round(w * 0.52)), int(round(shelf_y + h * 0.04))),
            (int(round(w * 0.08)), int(round(h * 0.05))),
            0,
            0,
            360,
            (135, 165, 215),
            -1,
        )

    # Apply lighting effects
    img_f = canvas.astype(np.float32)
    if lighting_level == "low":
        img_f *= 0.30
    elif lighting_level == "harsh":
        img_f *= 1.35
        yy, xx = np.ogrid[:h, :w]
        glare = np.exp(-(((xx - w * 0.5) / (w * 0.22)) ** 2 + ((yy - h * 0.35) / (h * 0.20)) ** 2))
        img_f += glare[..., None] * 110.0
    elif lighting_level == "uneven":
        grad = np.linspace(0.35, 1.15, w, dtype=np.float32)[None, :, None]
        img_f *= grad

    # Subtle per-frame sensor noise so every frame is physically distinct (unique SHA-256)
    noise = rng.normal(loc=0.0, scale=2.2, size=(h, w, 3)).astype(np.float32)
    img_u8 = np.clip(img_f + noise, 0, 255).astype(np.uint8)
    if (w, h) != (req_w, req_h):
        img_u8 = cv2.resize(img_u8, (req_w, req_h), interpolation=cv2.INTER_AREA)
    return img_u8, boxes


def _build_configured_capture_factory(
    user_factory: Callable[[int | str], Any] | None,
    width: int | None,
    height: int | None,
) -> Callable[[int | str], Any]:
    """Wrap `cv2.VideoCapture` or `user_factory` to apply requested width/height."""
    base_factory = user_factory if user_factory is not None else cv2.VideoCapture

    def _factory(arg: int | str) -> Any:
        cap = base_factory(arg)
        if cap is not None and hasattr(cap, "set"):
            if width is not None:
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                except Exception:
                    pass
            if height is not None:
                try:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                except Exception:
                    pass
        return cap

    return _factory


def _is_synthetic_source(source: int | str | Path) -> bool:
    return isinstance(source, str) and source.strip().lower() in {"synthetic", "demo"}


def capture_session(
    config: SessionCaptureConfig,
    *,
    capture_factory: Callable[[int | str], Any] | None = None,
    time_fn: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> SessionCaptureResult:
    """Capture timestamped raw frames for a single session and write manifest & metadata.

    Parameters
    ----------
    config:
        Validated :class:`SessionCaptureConfig`.
    capture_factory:
        Optional mockable capture constructor passed through to :class:`FrameSource`.
    time_fn / sleep_fn:
        Optional clock and sleep hooks (defaults to `time.time` and `time.sleep`) for
        deterministic headless testing without real wall-clock waits.
    """
    clock = time_fn if time_fn is not None else time.time
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    session_dir = config.out_dir / config.session_id
    if session_dir.exists():
        if not config.overwrite:
            raise FileExistsError(
                f"Session directory already exists: {session_dir}. Pass overwrite=True / --overwrite to replace."
            )
        shutil.rmtree(session_dir)

    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    labels_dir: Path | None = None
    if config.emit_synthetic_labels:
        labels_dir = session_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

    synthetic_mode = _is_synthetic_source(config.source)
    frame_source: FrameSource | None = None
    completed = False
    try:
        if not synthetic_mode:
            wrapped_factory = _build_configured_capture_factory(capture_factory, config.width, config.height)
            frame_source = FrameSource(
                source=config.source,
                source_type=config.source_type,  # type: ignore[arg-type]
                loop=False,
                capture_factory=wrapped_factory,
            )
            if not frame_source.open():
                raise RuntimeError(f"Unable to open frame source: {config.source!r} (type={config.source_type!r}).")

            for _ in range(config.warmup_frames):
                if frame_source.read() is None:
                    break

        start_epoch_s = float(clock())
        started_at_utc, _ = format_utc_timestamps(int(round(start_epoch_s * 1000.0)))
        prev_epoch_ms = int(round(start_epoch_s * 1000.0)) - 1
        expected_res: tuple[int, int] | None = None
        records: list[CapturedFrameRecord] = []

        frame_idx = 0
        while True:
            if config.max_frames is not None and frame_idx >= config.max_frames:
                break
            now_s = float(clock())
            if config.duration_s is not None and frame_idx > 0 and (now_s - start_epoch_s) >= config.duration_s:
                break

            if frame_idx > 0 and config.interval_s > 0.0:
                target_s = start_epoch_s + frame_idx * config.interval_s
                if config.duration_s is not None and (target_s - start_epoch_s) >= config.duration_s:
                    break
                remaining_s = target_s - now_s
                if remaining_s > 0.0:
                    sleeper(remaining_s)
                    now_s = float(clock())
                if config.duration_s is not None and (now_s - start_epoch_s) >= config.duration_s:
                    break

            frame_idx += 1
            yolo_boxes: list[tuple[int, float, float, float, float]] = []
            if synthetic_mode:
                syn_w = config.width or 640
                syn_h = config.height or 480
                frame_bgr, yolo_boxes = generate_synthetic_shelf_frame(
                    width=syn_w,
                    height=syn_h,
                    scenario=config.scenario,
                    gt_count=config.gt_count,
                    occlusion_level=config.occlusion_level,
                    lighting_level=config.lighting_level,
                    frame_idx=frame_idx,
                    seed=config.seed,
                )
            else:
                assert frame_source is not None
                pkt = frame_source.read()
                if pkt is None:
                    break
                frame_bgr = pkt.frame_bgr

            if config.resize_to_target and config.width is not None and config.height is not None:
                cur_h, cur_w = frame_bgr.shape[:2]
                if (cur_w, cur_h) != (config.width, config.height):
                    frame_bgr = cv2.resize(frame_bgr, (config.width, config.height), interpolation=cv2.INTER_AREA)

            cur_h, cur_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            if expected_res is None:
                expected_res = (cur_w, cur_h)
            elif config.require_uniform_resolution and (cur_w, cur_h) != expected_res:
                raise ValueError(
                    f"Non-uniform frame resolution in session {config.session_id!r}: "
                    f"expected {expected_res}, got {(cur_w, cur_h)} at frame {frame_idx}."
                )

            raw_ms = int(round(float(clock()) * 1000.0))
            epoch_ms = max(raw_ms, prev_epoch_ms + 1)
            prev_epoch_ms = epoch_ms
            ts_utc, file_stamp = format_utc_timestamps(epoch_ms)

            stem = f"{config.session_id}_{frame_idx:04d}_{file_stamp}"
            file_name = f"{stem}{config.image_ext}"
            out_img = frames_dir / file_name

            encode_params = [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality] if config.image_ext in {".jpg", ".jpeg"} else []
            ok = cv2.imwrite(str(out_img), frame_bgr, encode_params)
            if not ok:
                raise RuntimeError(f"Failed to write captured frame to {out_img}")

            if labels_dir is not None and synthetic_mode:
                lbl_lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in yolo_boxes]
                (labels_dir / f"{stem}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

            mean_luma, lap_var = compute_frame_quality_metrics(frame_bgr)
            digest = sha256_file(out_img)
            records.append(
                CapturedFrameRecord(
                    frame_idx=frame_idx,
                    timestamp_utc=ts_utc,
                    timestamp_epoch_ms=epoch_ms,
                    file_name=file_name,
                    rel_path=f"frames/{file_name}",
                    session_id=config.session_id,
                    scenario=config.scenario,
                    sku=config.sku,
                    gt_count="" if config.gt_count is None else str(config.gt_count),
                    occlusion_level=config.occlusion_level,
                    lighting_level=config.lighting_level,
                    width=cur_w,
                    height=cur_h,
                    mean_luma=mean_luma,
                    blur_laplacian_var=lap_var,
                    sha256=digest,
                )
            )

        if not records:
            raise RuntimeError(f"Zero frames were captured for session {config.session_id!r} from source {config.source!r}.")

        finished_at_utc, _ = format_utc_timestamps(max(prev_epoch_ms, int(round(float(clock()) * 1000.0))))
        manifest_csv = session_dir / "frames_manifest.csv"
        with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDNAMES)
            writer.writeheader()
            for rec in records:
                writer.writerow(asdict(rec))

        assert expected_res is not None
        meta: dict[str, Any] = {
            "session_id": config.session_id,
            "scenario": config.scenario,
            "sku": config.sku,
            "gt_count": config.gt_count,
            "occlusion_level": config.occlusion_level,
            "lighting_level": config.lighting_level,
            "lux_measured": config.lux_measured,
            "source": str(config.source),
            "source_type": "synthetic" if synthetic_mode else str(config.source_type),
            "interval_s": config.interval_s,
            "warmup_frames": config.warmup_frames,
            "frame_count": len(records),
            "resolution": {"width": expected_res[0], "height": expected_res[1]},
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "rig_notes": config.rig_notes,
            "schema_version": "s05-v1",
        }
        metadata_json = session_dir / "session_meta.json"
        metadata_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        completed = True
    finally:
        if frame_source is not None:
            frame_source.close()
        if not completed and session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)

    return SessionCaptureResult(
        session_id=config.session_id,
        session_dir=session_dir,
        frames_dir=frames_dir,
        manifest_csv=manifest_csv,
        metadata_json=metadata_json,
        labels_dir=labels_dir,
        frame_count=len(records),
        resolution=expected_res,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        records=tuple(records),
    )


def _parse_source_arg(raw: str) -> int | str:
    txt = str(raw).strip()
    if txt.isdigit():
        return int(txt)
    return txt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m vision.session_capture",
        description="Automated timestamped & session-based smart shelf image capture (Sprint 05 S05-C1).",
    )
    p.add_argument("--session", required=True, help="Unique session ID (e.g. sess_A_01).")
    p.add_argument("--out", type=Path, default=Path("data/raw/sessions"), help="Root output directory for sessions.")
    p.add_argument("--source", default="synthetic", help="Camera index (0), RTSP URL, video, image dir, or 'synthetic'.")
    p.add_argument("--source-type", default="auto", choices=["auto", "camera", "rtsp", "video", "image_dir"])
    p.add_argument("--scenario", default="A", choices=list(VALID_SCENARIOS), help="Experimental scenario A-F.")
    p.add_argument("--sku", default="COCA_CAN_330ML", help="Primary SKU identifier.")
    p.add_argument("--gt-count", type=int, default=None, help="Optional ground-truth product count for this session.")
    p.add_argument("--occlusion", default="none", choices=list(OCCLUSION_LEVELS))
    p.add_argument("--lighting", default="normal", choices=list(LIGHTING_LEVELS))
    p.add_argument("--lux", type=float, default=None, help="Measured ambient illuminance in lux.")
    p.add_argument("--interval", type=float, default=1.0, help="Capture interval in seconds (0 for max speed).")
    p.add_argument("--max-frames", type=int, default=10, help="Maximum frames to capture (pass 0 to rely on --duration).")
    p.add_argument("--duration", type=float, default=None, help="Optional capture duration in seconds.")
    p.add_argument("--width", type=int, default=1280, help="Requested frame width.")
    p.add_argument("--height", type=int, default=720, help="Requested frame height.")
    p.add_argument("--resize", action="store_true", help="Resize frames to --width x --height if source differs.")
    p.add_argument("--allow-mixed-resolution", action="store_true", help="Disable strict uniform-resolution check.")
    p.add_argument("--ext", default=".jpg", choices=[".jpg", ".jpeg", ".png"], help="Output image file extension.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing session directory if present.")
    p.add_argument("--emit-synthetic-labels", action="store_true", help="Also write YOLO labels when source=synthetic.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for synthetic mode.")
    p.add_argument("--warmup-frames", type=int, default=0, help="Initial frames to discard for camera exposure stabilization.")
    p.add_argument("--rig-notes", default="", help="Optional camera rig / placement notes.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    max_frames = None if args.max_frames == 0 else args.max_frames
    cfg = SessionCaptureConfig(
        session_id=args.session,
        out_dir=args.out,
        source=_parse_source_arg(args.source),
        source_type=args.source_type,
        scenario=args.scenario,
        sku=args.sku,
        gt_count=args.gt_count,
        occlusion_level=args.occlusion,
        lighting_level=args.lighting,
        lux_measured=args.lux,
        interval_s=args.interval,
        max_frames=max_frames,
        duration_s=args.duration,
        width=args.width,
        height=args.height,
        resize_to_target=args.resize,
        require_uniform_resolution=not args.allow_mixed_resolution,
        image_ext=args.ext,
        overwrite=args.overwrite,
        emit_synthetic_labels=args.emit_synthetic_labels,
        seed=args.seed,
        warmup_frames=args.warmup_frames,
        rig_notes=args.rig_notes,
    )
    res = capture_session(cfg)
    print(
        f"[OK] Captured {res.frame_count} frames ({res.resolution[0]}x{res.resolution[1]}) "
        f"for session '{res.session_id}' -> {res.session_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
