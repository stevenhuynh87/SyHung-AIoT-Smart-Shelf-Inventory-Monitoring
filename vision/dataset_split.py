"""Sprint 05 (S05-C2): YOLO Dataset Normalization & Session-Based Train/Val/Test Split.

Prevents frame-level data leakage by splitting strictly at the ``session_id`` level
(with scenario stratification) rather than splitting individual frames randomly.

Supports two input layouts:
1. Session directory tree produced by :mod:`vision.session_capture`:
       <sessions_root>/<session_id>/frames/*.jpg
       <sessions_root>/<session_id>/labels/*.txt   (or separate --labels-dir)
       <sessions_root>/<session_id>/session_meta.json
       <sessions_root>/<session_id>/frames_manifest.csv
2. Flat images + labels + manifest CSV (with a ``session_id`` column).

Outputs standard Ultralytics YOLO layout:
    <out_dir>/
        data.yaml
        classes.txt
        split_manifest.csv
        split_report.json
        audit_10pct.csv
        images/{train,val,test}/<session_id>__<stem>.jpg
        labels/{train,val,test}/<session_id>__<stem>.txt
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import shutil
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2

from vision.labeling.labeling_utils import (
    NON_PRODUCT_CLASSES,
    load_classes,
    natural_key,
)
from vision.session_capture import (
    SessionCaptureConfig,
    capture_session,
    sha256_file,
)


DEFAULT_CLASSES_PATH = Path(__file__).resolve().parent / "labeling" / "classes.txt"
SPLITS: tuple[str, ...] = ("train", "val", "test")
SUPPORTED_IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

SPLIT_MANIFEST_FIELDNAMES: list[str] = [
    "sample_id",
    "session_id",
    "split",
    "scenario",
    "sku",
    "gt_count",
    "occlusion_level",
    "lighting_level",
    "width",
    "height",
    "num_boxes",
    "product_boxes",
    "foreign_boxes",
    "sha256",
    "image_relpath",
    "label_relpath",
    "source_image",
]


@dataclass(frozen=True)
class YoloBox:
    """Normalized axis-aligned YOLO bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        x1 = min(1.0, max(0.0, float(self.x_center) - float(self.width) / 2.0))
        y1 = min(1.0, max(0.0, float(self.y_center) - float(self.height) / 2.0))
        x2 = min(1.0, max(0.0, float(self.x_center) + float(self.width) / 2.0))
        y2 = min(1.0, max(0.0, float(self.y_center) + float(self.height) / 2.0))
        w = max(1e-6, min(1.0, x2 - x1))
        h = max(1e-6, min(1.0, y2 - y1))
        xc = min(1.0 - w / 2.0, max(w / 2.0, (x1 + x2) / 2.0))
        yc = min(1.0 - h / 2.0, max(h / 2.0, (y1 + y2) / 2.0))
        return f"{self.class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


@dataclass(frozen=True)
class DatasetSample:
    """Single image + validated YOLO boxes tied to an immutable session_id."""

    sample_id: str
    session_id: str
    image_path: Path
    label_path: Path
    boxes: tuple[YoloBox, ...]
    width: int
    height: int
    sha256: str
    scenario: str = "unknown"
    sku: str = ""
    gt_count: str = ""
    occlusion_level: str = ""
    lighting_level: str = ""


@dataclass(frozen=True)
class SplitVerificationReport:
    """Verification result confirming 1:1 pairing, label validity, and zero leakage."""

    ok: bool
    split_counts: Dict[str, int]
    split_sessions: Dict[str, List[str]]
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duplicate_hashes_across_splits: Dict[str, List[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitBuildResult:
    """Artifacts and statistics produced by :func:`build_yolo_dataset`."""

    out_dir: Path
    data_yaml: Path
    manifest_csv: Path
    report_json: Path
    audit_csv: Path
    split_counts: Dict[str, int]
    split_sessions: Dict[str, List[str]]
    audit_count: int
    verification: SplitVerificationReport


def parse_and_validate_yolo_file(
    label_path: Path,
    num_classes: int,
) -> tuple[YoloBox, ...]:
    """Parse and strictly validate a YOLO label file (empty file allowed for negative samples)."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing YOLO label file: {label_path}")

    boxes: list[YoloBox] = []
    for ln, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{ln}: expected 5 fields, got {len(parts)}.")
        try:
            cid = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{ln}: non-numeric field ({exc}).") from exc

        if not (0 <= cid < num_classes):
            raise ValueError(f"{label_path}:{ln}: class_id {cid} out of range 0..{num_classes - 1}.")
        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            raise ValueError(f"{label_path}:{ln}: non-finite coordinates.")
        if w <= 0.0 or h <= 0.0 or w > 1.0 + 1e-6 or h > 1.0 + 1e-6:
            raise ValueError(f"{label_path}:{ln}: invalid box size w={w}, h={h}.")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            raise ValueError(f"{label_path}:{ln}: center ({xc}, {yc}) outside [0, 1].")
        if xc - w / 2.0 < -1e-5 or xc + w / 2.0 > 1.0 + 1e-5 or yc - h / 2.0 < -1e-5 or yc + h / 2.0 > 1.0 + 1e-5:
            raise ValueError(f"{label_path}:{ln}: box exceeds normalized image bounds [0, 1].")

        boxes.append(YoloBox(class_id=cid, x_center=xc, y_center=yc, width=w, height=h))
    return tuple(boxes)


def _read_image_dimensions(image_path: Path) -> tuple[int, int]:
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        raise ValueError(f"Unreadable or empty image file: {image_path}")
    h, w = img.shape[:2]
    return int(w), int(h)


def _resolve_label_file(
    img_path: Path,
    session_dir: Path,
    session_id: str,
    labels_dir: Path | None,
) -> Path | None:
    stem = img_path.stem
    candidates: list[Path] = []
    if labels_dir is not None:
        candidates.append(labels_dir / session_id / f"{stem}.txt")
        candidates.append(labels_dir / f"{stem}.txt")
    candidates.append(session_dir / "labels" / f"{stem}.txt")
    candidates.append(img_path.with_suffix(".txt"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_manifest_rows(manifest_path: Path) -> Dict[str, Dict[str, str]]:
    if not manifest_path.is_file():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fname = (row.get("file_name") or "").strip()
            if fname:
                out[fname] = {k: (v or "").strip() for k, v in row.items()}
                out[Path(fname).stem] = out[fname]
    return out


def discover_session_samples(
    sessions_root: Path,
    classes: Sequence[str],
    *,
    labels_dir: Path | None = None,
    allow_missing_labels: bool = False,
    require_uniform_resolution: bool = True,
) -> List[DatasetSample]:
    """Load and validate samples from a directory of capture sessions."""
    sessions_root = Path(sessions_root)
    if not sessions_root.is_dir():
        raise FileNotFoundError(f"Sessions root directory not found: {sessions_root}")

    session_dirs = sorted((d for d in sessions_root.iterdir() if d.is_dir()), key=lambda p: natural_key(p.name))
    if not session_dirs:
        raise FileNotFoundError(f"No session directories found under: {sessions_root}")

    samples: list[DatasetSample] = []
    seen_sample_ids: set[str] = set()
    ref_resolution: tuple[int, int] | None = None

    for sdir in session_dirs:
        session_id = sdir.name
        meta: dict[str, Any] = {}
        meta_path = sdir / "session_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            session_id = str(meta.get("session_id") or session_id).strip()

        manifest_map = _load_manifest_rows(sdir / "frames_manifest.csv")
        img_search_dir = sdir / "frames" if (sdir / "frames").is_dir() else (sdir / "images" if (sdir / "images").is_dir() else sdir)
        images = sorted(
            (p for p in img_search_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES),
            key=lambda p: natural_key(p.name),
        )
        if not images:
            continue

        for img_path in images:
            lbl_path = _resolve_label_file(img_path, sdir, session_id, labels_dir)
            if lbl_path is None:
                if allow_missing_labels:
                    continue
                raise FileNotFoundError(
                    f"Missing YOLO label for image '{img_path}' in session '{session_id}'."
                )

            boxes = parse_and_validate_yolo_file(lbl_path, len(classes))
            w, h = _read_image_dimensions(img_path)
            if ref_resolution is None:
                ref_resolution = (w, h)
            elif require_uniform_resolution and (w, h) != ref_resolution:
                raise ValueError(
                    f"Non-uniform image resolution for {img_path}: expected {ref_resolution}, got {(w, h)}."
                )

            row = manifest_map.get(img_path.name) or manifest_map.get(img_path.stem) or {}
            digest = row.get("sha256") or sha256_file(img_path)
            scenario = row.get("scenario") or str(meta.get("scenario") or "unknown")
            sku = row.get("sku") or str(meta.get("sku") or "")
            gt_count = row.get("gt_count") if row.get("gt_count", "") != "" else ("" if meta.get("gt_count") is None else str(meta.get("gt_count")))
            occ = row.get("occlusion_level") or str(meta.get("occlusion_level") or "")
            lit = row.get("lighting_level") or str(meta.get("lighting_level") or "")

            stem = img_path.stem
            base_id = stem if stem.startswith(f"{session_id}_") else f"{session_id}__{stem}"
            sample_id = base_id
            suffix_idx = 1
            while sample_id in seen_sample_ids:
                suffix_idx += 1
                sample_id = f"{base_id}_{suffix_idx}"
            seen_sample_ids.add(sample_id)

            samples.append(
                DatasetSample(
                    sample_id=sample_id,
                    session_id=session_id,
                    image_path=img_path,
                    label_path=lbl_path,
                    boxes=boxes,
                    width=w,
                    height=h,
                    sha256=digest,
                    scenario=scenario,
                    sku=sku,
                    gt_count=gt_count,
                    occlusion_level=occ,
                    lighting_level=lit,
                )
            )

    if not samples:
        raise ValueError(f"No valid labeled image samples discovered under {sessions_root}.")
    return samples


def discover_manifest_samples(
    images_dir: Path,
    labels_dir: Path,
    manifest_csv: Path,
    classes: Sequence[str],
    *,
    require_uniform_resolution: bool = True,
) -> List[DatasetSample]:
    """Load and validate samples from flat ``images/`` + ``labels/`` using a CSV with ``session_id``."""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    manifest_csv = Path(manifest_csv)
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    samples: list[DatasetSample] = []
    seen_sample_ids: set[str] = set()
    ref_resolution: tuple[int, int] | None = None

    with open(manifest_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "session_id" not in reader.fieldnames:
            raise ValueError(f"Manifest CSV {manifest_csv} must contain a 'session_id' column.")
        for row in reader:
            session_id = (row.get("session_id") or "").strip()
            if not session_id:
                raise ValueError(f"Empty session_id encountered in {manifest_csv}: {row}")
            file_name = (row.get("file_name") or "").strip()
            rel_or_frame = (row.get("rel_path") or row.get("frame_path") or "").strip()
            image_id = (row.get("image_id") or "").strip()

            img_path: Path | None = None
            if file_name and (images_dir / file_name).is_file():
                img_path = images_dir / file_name
            elif rel_or_frame:
                cand_rel = images_dir / rel_or_frame
                cand_name = images_dir / Path(rel_or_frame.replace("\\", "/")).name
                if cand_rel.is_file():
                    img_path = cand_rel
                elif cand_name.is_file():
                    img_path = cand_name
            if img_path is None and image_id:
                for ext in SUPPORTED_IMAGE_SUFFIXES:
                    cand = images_dir / f"{image_id}{ext}"
                    if cand.is_file():
                        img_path = cand
                        break
            if img_path is None:
                raise FileNotFoundError(f"Image not found in {images_dir} for manifest row {row}")

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            boxes = parse_and_validate_yolo_file(lbl_path, len(classes))
            w, h = _read_image_dimensions(img_path)
            if ref_resolution is None:
                ref_resolution = (w, h)
            elif require_uniform_resolution and (w, h) != ref_resolution:
                raise ValueError(
                    f"Non-uniform image resolution for {img_path}: expected {ref_resolution}, got {(w, h)}."
                )

            base_id = img_path.stem if img_path.stem.startswith(f"{session_id}_") else f"{session_id}__{img_path.stem}"
            sample_id = base_id
            suffix_idx = 1
            while sample_id in seen_sample_ids:
                suffix_idx += 1
                sample_id = f"{base_id}_{suffix_idx}"
            seen_sample_ids.add(sample_id)

            samples.append(
                DatasetSample(
                    sample_id=sample_id,
                    session_id=session_id,
                    image_path=img_path,
                    label_path=lbl_path,
                    boxes=boxes,
                    width=w,
                    height=h,
                    sha256=(row.get("sha256") or "").strip() or sha256_file(img_path),
                    scenario=(row.get("scenario") or "unknown").strip() or "unknown",
                    sku=(row.get("sku") or "").strip(),
                    gt_count=(row.get("gt_count") or "").strip(),
                    occlusion_level=(row.get("occlusion_level") or "").strip(),
                    lighting_level=(row.get("lighting_level") or "").strip(),
                )
            )

    if not samples:
        raise ValueError(f"Manifest CSV {manifest_csv} yielded zero samples.")
    return samples


def split_sessions(
    samples: Sequence[DatasetSample],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[DatasetSample]]:
    """Assign entire sessions to ``train``, ``val``, ``test`` with scenario stratification.

    Raises ``ValueError`` if ratios are invalid or if there are fewer distinct sessions
    than non-zero splits (guaranteeing zero session-level data leakage).
    """
    if not samples:
        raise ValueError("Cannot split an empty sample collection.")

    ratios: dict[str, float] = {
        "train": float(train_ratio),
        "val": float(val_ratio),
        "test": float(test_ratio),
    }
    for name, r in ratios.items():
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"Split ratio '{name}' must be finite and >= 0.0; got {r}.")
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0; got {total_ratio:.6f}.")

    active_splits = [s for s in SPLITS if ratios[s] > 0.0]
    if not active_splits:
        raise ValueError("At least one split ratio must be > 0.0.")

    by_session: dict[str, list[DatasetSample]] = {}
    for sample in samples:
        by_session.setdefault(sample.session_id, []).append(sample)

    if len(by_session) < len(active_splits):
        raise ValueError(
            f"Need at least {len(active_splits)} distinct sessions for non-empty {active_splits} splits "
            f"without data leakage; got only {len(by_session)} session(s): {sorted(by_session)}."
        )

    # Group sessions by dominant scenario for stratified group assignment
    session_meta: list[tuple[str, str, int]] = []
    for sid in sorted(by_session, key=natural_key):
        s_samples = by_session[sid]
        scenario_counts: dict[str, int] = {}
        for item in s_samples:
            scenario_counts[item.scenario] = scenario_counts.get(item.scenario, 0) + 1
        dominant_scenario = max(sorted(scenario_counts), key=lambda k: scenario_counts[k])
        session_meta.append((sid, dominant_scenario, len(s_samples)))

    rng = random.Random(seed)
    by_scenario: dict[str, list[tuple[str, int]]] = {}
    for sid, scen, count in session_meta:
        by_scenario.setdefault(scen, []).append((sid, count))

    # Process scenarios with the most sessions (and most total frames on ties) first
    scenario_order = sorted(
        by_scenario,
        key=lambda sc: (-len(by_scenario[sc]), -sum(cnt for _, cnt in by_scenario[sc]), sc),
    )
    total_images = len(samples)
    target_counts = {s: total_images * ratios[s] for s in active_splits}
    cur_counts = {s: 0 for s in active_splits}
    cur_sessions: dict[str, list[str]] = {s: [] for s in active_splits}
    scen_splits: dict[str, set[str]] = {sc: set() for sc in by_scenario}

    flat_queue: list[tuple[str, str, int]] = []
    for sc in scenario_order:
        grp = list(by_scenario[sc])
        rng.shuffle(grp)
        for sid, cnt in grp:
            flat_queue.append((sid, sc, cnt))

    total_remaining = len(flat_queue)
    for idx, (sid, sc, cnt) in enumerate(flat_queue):
        remaining_after_this = total_remaining - idx - 1
        empty_splits = [s for s in active_splits if not cur_sessions[s]]

        if empty_splits and remaining_after_this < len(empty_splits):
            # Must fill empty splits to guarantee non-empty session sets
            candidates = empty_splits
        else:
            candidates = active_splits

        # Prefer splits that have not yet seen this scenario to maximize stratification
        unseen_for_scen = [s for s in candidates if s not in scen_splits[sc]]
        if unseen_for_scen:
            candidates = unseen_for_scen

        # Pick split with smallest current_count / target_count ratio (tie-break: higher target, split order)
        chosen_split = min(
            candidates,
            key=lambda s: (
                cur_counts[s] / max(target_counts[s], 1e-9),
                -ratios[s],
                SPLITS.index(s),
            ),
        )
        cur_sessions[chosen_split].append(sid)
        cur_counts[chosen_split] += cnt
        scen_splits[sc].add(chosen_split)

    assigned: dict[str, list[DatasetSample]] = {s: [] for s in SPLITS}
    for s in active_splits:
        for sid in cur_sessions[s]:
            assigned[s].extend(by_session[sid])
        assigned[s].sort(key=lambda item: natural_key(item.sample_id))
    return assigned


def write_yolo_data_yaml(
    out_dir: Path,
    classes: Sequence[str],
    has_test: bool = True,
) -> Path:
    """Write Ultralytics-compatible ``data.yaml`` with train/val(/test) paths."""
    resolved = Path(out_dir).resolve()
    lines = [
        f"path: {resolved.as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        lines.append("test: images/test")
    lines.append(f"nc: {len(classes)}")
    lines.append("names:")
    for idx, name in enumerate(classes):
        lines.append(f"  {idx}: {name}")
    yaml_path = Path(out_dir) / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def select_audit_samples(
    rows: Sequence[Mapping[str, Any]],
    fraction: float = 0.10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically select ~10% of labeled samples across scenarios/sessions for peer QC."""
    if not rows or float(fraction) <= 0.0:
        return []
    n_audit = min(len(rows), max(1, int(math.ceil(len(rows) * float(fraction)))))
    rng = random.Random(seed)

    # Group indices by (split, scenario, session_id) for balanced cross-audit coverage
    buckets: dict[tuple[str, str, str], list[int]] = {}
    for idx, row in enumerate(rows):
        key = (
            str(row.get("split") or ""),
            str(row.get("scenario") or ""),
            str(row.get("session_id") or ""),
        )
        buckets.setdefault(key, []).append(idx)

    bucket_keys = sorted(buckets.keys())
    rng.shuffle(bucket_keys)
    for key in bucket_keys:
        rng.shuffle(buckets[key])

    selected: list[int] = []
    while len(selected) < n_audit:
        progressed = False
        for key in bucket_keys:
            if buckets[key] and len(selected) < n_audit:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break

    return [dict(rows[i]) for i in sorted(selected)]


def verify_yolo_split(
    out_dir: Path,
    classes: Sequence[str],
    *,
    allow_duplicate_hashes: bool = False,
    require_uniform_resolution: bool = True,
) -> SplitVerificationReport:
    """Verify normalized YOLO split integrity, uniform resolution, and zero leakage."""
    out_path = Path(out_dir)
    errors: list[str] = []
    warnings: list[str] = []
    manifest_csv = out_path / "split_manifest.csv"
    if not manifest_csv.is_file():
        return SplitVerificationReport(
            ok=False,
            split_counts={},
            split_sessions={},
            errors=[f"Missing split_manifest.csv in {out_path}"],
        )

    split_sessions_set: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_stems_manifest: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_hashes: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}

    with open(manifest_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split = (row.get("split") or "").strip()
            sid = (row.get("session_id") or "").strip()
            sample_id = (row.get("sample_id") or "").strip()
            if split not in SPLITS:
                errors.append(f"Invalid split {split!r} in manifest for {sample_id}")
                continue
            if not sid:
                errors.append(f"Empty session_id in manifest for {sample_id}")
                continue
            if not sample_id:
                errors.append(f"Empty sample_id in manifest for split {split}")
                continue
            split_sessions_set[split].add(sid)
            split_stems_manifest[split].add(sample_id)

    # 1. Disjoint session check
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            overlap_sess = split_sessions_set[s1] & split_sessions_set[s2]
            if overlap_sess:
                errors.append(f"Session data leakage between {s1} and {s2}: {sorted(overlap_sess)}")
            overlap_stems = split_stems_manifest[s1] & split_stems_manifest[s2]
            if overlap_stems:
                errors.append(f"Sample ID overlap between {s1} and {s2}: {sorted(overlap_stems)[:5]}")

    # 2. On-disk 1:1 image/label + YOLO format + resolution + SHA-256 duplicate check
    split_counts: dict[str, int] = {}
    ref_resolution: tuple[int, int] | None = None
    for split in SPLITS:
        img_dir = out_path / "images" / split
        lbl_dir = out_path / "labels" / split
        if not img_dir.is_dir() and not lbl_dir.is_dir():
            split_counts[split] = 0
            if split_stems_manifest[split]:
                errors.append(f"Manifest lists {len(split_stems_manifest[split])} samples for '{split}', but directories missing.")
            continue

        imgs = sorted(
            (p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES),
            key=lambda p: natural_key(p.name),
        ) if img_dir.is_dir() else []
        lbls = sorted(lbl_dir.glob("*.txt"), key=lambda p: natural_key(p.name)) if lbl_dir.is_dir() else []
        split_counts[split] = len(imgs)

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        if img_stems != lbl_stems:
            errors.append(
                f"Split '{split}': image/label mismatch (missing_labels={sorted(img_stems - lbl_stems)[:5]}, "
                f"orphan_labels={sorted(lbl_stems - img_stems)[:5]})."
            )
        if img_stems != split_stems_manifest[split]:
            errors.append(f"Split '{split}': on-disk images do not match split_manifest.csv.")

        for img_p in imgs:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.is_file():
                try:
                    parse_and_validate_yolo_file(lbl_p, len(classes))
                except (ValueError, FileNotFoundError) as exc:
                    errors.append(f"[{split}] {exc}")
            try:
                w, h = _read_image_dimensions(img_p)
                if ref_resolution is None:
                    ref_resolution = (w, h)
                elif require_uniform_resolution and (w, h) != ref_resolution:
                    errors.append(
                        f"[{split}] Non-uniform image resolution for {img_p.name}: expected {ref_resolution}, got {(w, h)}."
                    )
            except ValueError as exc:
                errors.append(f"[{split}] {exc}")

            digest = sha256_file(img_p)
            split_hashes[split].setdefault(digest, []).append(f"{split}/{img_p.name}")

    # 3. Cross-split SHA-256 content duplication check
    dup_hashes: dict[str, list[str]] = {}
    all_hashes: dict[str, dict[str, list[str]]] = {}
    for split, hmap in split_hashes.items():
        for digest, files in hmap.items():
            all_hashes.setdefault(digest, {})[split] = files
    for digest, by_sp in all_hashes.items():
        if len(by_sp) > 1:
            combined = [item for files in by_sp.values() for item in files]
            dup_hashes[digest] = combined
            msg = f"Duplicate image content (SHA-256={digest[:12]}...) across splits: {combined}"
            if allow_duplicate_hashes:
                warnings.append(msg)
            else:
                errors.append(msg)

    return SplitVerificationReport(
        ok=not errors,
        split_counts=split_counts,
        split_sessions={s: sorted(split_sessions_set[s], key=natural_key) for s in SPLITS},
        errors=errors,
        warnings=warnings,
        duplicate_hashes_across_splits=dup_hashes,
    )


def build_yolo_dataset(
    samples: Sequence[DatasetSample],
    out_dir: Path,
    classes: Sequence[str],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    overwrite: bool = False,
    audit_fraction: float = 0.10,
    allow_duplicate_hashes: bool = False,
    require_uniform_resolution: bool = True,
) -> SplitBuildResult:
    """Normalize labels/images and write a session-split YOLO dataset to ``out_dir``."""
    out_path = Path(out_dir)
    if out_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_path}. Pass overwrite=True / --overwrite.")
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    completed = False
    try:
        assigned = split_sessions(
            samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

        manifest_rows: list[dict[str, Any]] = []
        scenario_dist: dict[str, dict[str, int]] = {s: {} for s in SPLITS}

        for split in SPLITS:
            split_samples = assigned[split]
            if not split_samples:
                continue
            img_dir = out_path / "images" / split
            lbl_dir = out_path / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for sample in split_samples:
                ext = sample.image_path.suffix.lower()
                if ext not in SUPPORTED_IMAGE_SUFFIXES:
                    ext = ".jpg"
                dst_img = img_dir / f"{sample.sample_id}{ext}"
                dst_lbl = lbl_dir / f"{sample.sample_id}.txt"

                shutil.copy2(sample.image_path, dst_img)
                norm_lines = [box.to_yolo_line() for box in sample.boxes]
                dst_lbl.write_text("\n".join(norm_lines) + ("\n" if norm_lines else ""), encoding="utf-8")

                product_boxes = sum(1 for b in sample.boxes if classes[b.class_id] not in NON_PRODUCT_CLASSES)
                foreign_boxes = len(sample.boxes) - product_boxes
                scenario_dist[split][sample.scenario] = scenario_dist[split].get(sample.scenario, 0) + 1

                manifest_rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "session_id": sample.session_id,
                        "split": split,
                        "scenario": sample.scenario,
                        "sku": sample.sku,
                        "gt_count": sample.gt_count,
                        "occlusion_level": sample.occlusion_level,
                        "lighting_level": sample.lighting_level,
                        "width": sample.width,
                        "height": sample.height,
                        "num_boxes": len(sample.boxes),
                        "product_boxes": product_boxes,
                        "foreign_boxes": foreign_boxes,
                        "sha256": sample.sha256,
                        "image_relpath": f"images/{split}/{dst_img.name}",
                        "label_relpath": f"labels/{split}/{dst_lbl.name}",
                        "source_image": sample.image_path.as_posix(),
                    }
                )

        (out_path / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
        data_yaml = write_yolo_data_yaml(out_path, classes, has_test=bool(assigned["test"]))

        manifest_csv = out_path / "split_manifest.csv"
        with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=SPLIT_MANIFEST_FIELDNAMES)
            writer.writeheader()
            writer.writerows(manifest_rows)

        audit_rows = select_audit_samples(manifest_rows, fraction=audit_fraction, seed=seed)
        audit_csv = out_path / "audit_10pct.csv"
        with open(audit_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=SPLIT_MANIFEST_FIELDNAMES)
            writer.writeheader()
            writer.writerows(audit_rows)

        verification = verify_yolo_split(
            out_path,
            classes,
            allow_duplicate_hashes=allow_duplicate_hashes,
            require_uniform_resolution=require_uniform_resolution,
        )
        if not verification.ok:
            raise ValueError(f"YOLO split verification failed: {verification.errors}")

        report_payload = {
            "seed": seed,
            "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "total_samples": len(manifest_rows),
            "split_counts": verification.split_counts,
            "split_sessions": verification.split_sessions,
            "scenario_distribution": scenario_dist,
            "audit_sample_count": len(audit_rows),
            "leakage_check_passed": verification.ok,
            "warnings": verification.warnings,
        }
        report_json = out_path / "split_report.json"
        report_json.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        completed = True
    finally:
        if not completed and out_path.exists():
            shutil.rmtree(out_path, ignore_errors=True)

    return SplitBuildResult(
        out_dir=out_path,
        data_yaml=data_yaml,
        manifest_csv=manifest_csv,
        report_json=report_json,
        audit_csv=audit_csv,
        split_counts=verification.split_counts,
        split_sessions=verification.split_sessions,
        audit_count=len(audit_rows),
        verification=verification,
    )


def generate_demo_sessions_dataset(
    sessions_root: Path,
    *,
    frames_per_session: int = 4,
    seed: int = 42,
) -> Path:
    """Create a 6-session (Scenarios A-F) synthetic dataset with YOLO labels for offline demos."""
    specs = [
        ("sess_A_baseline", "A", "COCA_CAN_330ML", 3, "none", "normal"),
        ("sess_B_occlusion", "B", "COCA_CAN_330ML", 6, "high", "normal"),
        ("sess_C_lowlight", "C", "AQUAFINA_500ML", 3, "none", "low"),
        ("sess_D_dynamic", "D", "VINAMILK_180ML", 4, "low", "normal"),
        ("sess_E_contact", "E", "OREO_PACK_120G", 2, "none", "uneven"),
        ("sess_F_conflict", "F", "OMACHI_CUP", 3, "medium", "harsh"),
    ]
    for idx, (sid, scen, sku, gt, occ, lit) in enumerate(specs):
        cfg = SessionCaptureConfig(
            session_id=sid,
            out_dir=sessions_root,
            source="synthetic",
            scenario=scen,
            sku=sku,
            gt_count=gt,
            occlusion_level=occ,
            lighting_level=lit,
            interval_s=0.0,
            max_frames=frames_per_session,
            width=640,
            height=480,
            overwrite=True,
            emit_synthetic_labels=True,
            seed=seed + idx * 100,
        )
        capture_session(cfg)
    return sessions_root


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m vision.dataset_split",
        description="Normalize YOLO dataset and split train/val/test strictly by session (Sprint 05 S05-C2).",
    )
    p.add_argument("--sessions-dir", type=Path, default=None, help="Root directory containing <session_id>/ folders.")
    p.add_argument("--images-dir", type=Path, default=None, help="Flat images dir (used with --manifest-csv).")
    p.add_argument("--labels-dir", type=Path, default=None, help="Optional labels dir override.")
    p.add_argument("--manifest-csv", type=Path, default=None, help="Manifest CSV with 'session_id' for flat layout.")
    p.add_argument("--out", type=Path, default=Path("data/processed/yolo_v0"), help="Output YOLO dataset directory.")
    p.add_argument("--classes", type=Path, default=DEFAULT_CLASSES_PATH, help="Path to classes.txt.")
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow-mixed-resolution", action="store_true")
    p.add_argument("--demo", action="store_true", help="Generate synthetic 6-session A-F dataset and split it.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    classes = load_classes(args.classes)

    if args.demo:
        demo_sessions = args.out.parent / f"{args.out.name}_demo_sessions"
        generate_demo_sessions_dataset(demo_sessions, frames_per_session=4, seed=args.seed)
        samples = discover_session_samples(
            demo_sessions,
            classes,
            require_uniform_resolution=not args.allow_mixed_resolution,
        )
        res = build_yolo_dataset(
            samples,
            args.out,
            classes,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            overwrite=True,
        )
    elif args.sessions_dir is not None:
        samples = discover_session_samples(
            args.sessions_dir,
            classes,
            labels_dir=args.labels_dir,
            require_uniform_resolution=not args.allow_mixed_resolution,
        )
        res = build_yolo_dataset(
            samples,
            args.out,
            classes,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            overwrite=args.overwrite,
            require_uniform_resolution=not args.allow_mixed_resolution,
        )
    elif args.images_dir is not None and args.labels_dir is not None and args.manifest_csv is not None:
        samples = discover_manifest_samples(
            args.images_dir,
            args.labels_dir,
            args.manifest_csv,
            classes,
            require_uniform_resolution=not args.allow_mixed_resolution,
        )
        res = build_yolo_dataset(
            samples,
            args.out,
            classes,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            overwrite=args.overwrite,
            require_uniform_resolution=not args.allow_mixed_resolution,
        )
    else:
        raise SystemExit("Specify --demo, --sessions-dir, or (--images-dir + --labels-dir + --manifest-csv).")

    print(
        f"[OK] Built YOLO dataset at {res.out_dir} | counts={res.split_counts} | "
        f"sessions={res.split_sessions} | audit_10pct={res.audit_count} | leakage_ok={res.verification.ok}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
