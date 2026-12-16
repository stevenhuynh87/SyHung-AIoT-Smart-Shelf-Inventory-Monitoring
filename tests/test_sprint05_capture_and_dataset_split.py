"""Unit and integration tests for Sprint 05 deliverables (S05-C1, S05-C2, S05-R1, S05-R2, S05-W1)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import pytest

from vision.dataset_split import (
    DEFAULT_CLASSES_PATH,
    build_yolo_dataset,
    discover_manifest_samples,
    discover_session_samples,
    generate_demo_sessions_dataset,
    main as split_main,
    parse_and_validate_yolo_file,
    split_sessions,
    verify_yolo_split,
)
from vision.labeling.labeling_utils import load_classes
from vision.session_capture import (
    SessionCaptureConfig,
    capture_session,
    main as capture_main,
)


ROOT = Path(__file__).resolve().parents[1]


class _FakeClock:
    """Deterministic virtual clock + sleeper for testing timed capture intervals."""

    def __init__(self, start_s: float = 1_790_000_000.0) -> None:
        self.now = start_s
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


class _MockVideoCapture:
    """Mock cv2.VideoCapture for testing webcam/camera capture without hardware."""

    def __init__(
        self,
        frames: list[np.ndarray],
        opened: bool = True,
        width_override: int | None = None,
        height_override: int | None = None,
    ) -> None:
        self._frames = list(frames)
        self._opened = opened
        self._idx = 0
        self.props: dict[int, float] = {}
        self._w_override = width_override
        self._h_override = height_override
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self):
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        if self._w_override is not None and self._h_override is not None:
            frame = cv2.resize(frame, (self._w_override, self._h_override))
        return True, frame

    def release(self) -> None:
        self.released = True


# ---------------------------------------------------------------------------
# S05-C1: Session-Based Timestamped Camera Capture Tests
# ---------------------------------------------------------------------------


def test_capture_session_synthetic_timed_and_metadata(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = SessionCaptureConfig(
        session_id="sess_A_01",
        out_dir=tmp_path / "sessions",
        source="synthetic",
        scenario="A",
        sku="COCA_CAN_330ML",
        gt_count=3,
        occlusion_level="none",
        lighting_level="normal",
        lux_measured=380.0,
        interval_s=1.5,
        max_frames=4,
        width=320,
        height=240,
        emit_synthetic_labels=True,
        seed=123,
        rig_notes="Top-front 25 deg",
    )
    res = capture_session(cfg, time_fn=clock.time, sleep_fn=clock.sleep)

    assert res.frame_count == 4
    assert res.resolution == (320, 240)
    assert len(clock.sleeps) == 3
    assert all(s == pytest.approx(1.5) for s in clock.sleeps)

    # Timestamps must be strictly monotonic and unique SHA-256 per frame
    epoch_ms_list = [r.timestamp_epoch_ms for r in res.records]
    assert epoch_ms_list == sorted(epoch_ms_list)
    assert len(set(epoch_ms_list)) == 4
    assert len({r.sha256 for r in res.records}) == 4

    # Manifest CSV and session_meta.json exist and validate
    with open(res.manifest_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert all(r["session_id"] == "sess_A_01" and r["scenario"] == "A" for r in rows)

    meta = json.loads(res.metadata_json.read_text(encoding="utf-8"))
    assert meta["frame_count"] == 4
    assert meta["lux_measured"] == pytest.approx(380.0)
    assert meta["resolution"] == {"width": 320, "height": 240}

    # Labels dir created when emit_synthetic_labels=True and 1:1 with frames
    assert res.labels_dir is not None
    assert len(list(res.labels_dir.glob("*.txt"))) == 4


def test_capture_session_duration_stopping_and_mock_camera(tmp_path: Path) -> None:
    clock = _FakeClock()
    raw_frames = [
        np.full((480, 640, 3), 50 + i * 20, dtype=np.uint8)
        for i in range(10)
    ]
    created_caps: list[_MockVideoCapture] = []

    def _mock_factory(arg):
        assert arg == 0
        cap = _MockVideoCapture(raw_frames)
        created_caps.append(cap)
        return cap

    cfg = SessionCaptureConfig(
        session_id="webcam_B_01",
        out_dir=tmp_path / "sessions",
        source=0,
        source_type="camera",
        scenario="B",
        occlusion_level="high",
        lighting_level="normal",
        interval_s=0.5,
        max_frames=None,
        duration_s=1.6,
        width=640,
        height=480,
    )
    res = capture_session(cfg, capture_factory=_mock_factory, time_fn=clock.time, sleep_fn=clock.sleep)

    # t=0.0 (frame 1), t=0.5 (frame 2), t=1.0 (frame 3), t=1.5 (frame 4), next target 2.0 >= 1.6 -> stop before sleeping
    assert res.frame_count == 4
    assert len(clock.sleeps) == 3
    assert len(created_caps) == 1
    assert created_caps[0].released is True
    assert created_caps[0].props[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert created_caps[0].props[cv2.CAP_PROP_FRAME_HEIGHT] == 480


def test_capture_session_duration_does_not_oversleep_and_warmup_frames(tmp_path: Path) -> None:
    clock = _FakeClock(start_s=1_790_000_000.0)
    cfg_dur = SessionCaptureConfig(
        session_id="no_oversleep",
        out_dir=tmp_path / "sessions",
        source="synthetic",
        interval_s=10.0,
        max_frames=None,
        duration_s=2.0,
        width=32,
        height=32,
    )
    res_dur = capture_session(cfg_dur, time_fn=clock.time, sleep_fn=clock.sleep)
    assert res_dur.frame_count == 1
    assert res_dur.resolution == (32, 32)
    assert clock.sleeps == []
    assert clock.now == pytest.approx(1_790_000_000.0)

    # Verify warmup_frames discards initial frames on live camera source
    raw_frames = [
        np.full((120, 160, 3), 20 + i * 30, dtype=np.uint8)
        for i in range(5)
    ]
    cfg_warm = SessionCaptureConfig(
        session_id="warmup_cam",
        out_dir=tmp_path / "sessions",
        source=0,
        source_type="camera",
        interval_s=0.0,
        max_frames=2,
        warmup_frames=3,
        width=160,
        height=120,
    )
    res_warm = capture_session(
        cfg_warm,
        capture_factory=lambda _arg: _MockVideoCapture(raw_frames),
        time_fn=clock.time,
        sleep_fn=clock.sleep,
    )
    assert res_warm.frame_count == 2
    # Warmup discarded frames 0,1,2 (luma 20, 50, 80); captured frames 3,4 (luma ~110, ~140)
    assert res_warm.records[0].mean_luma >= 105.0
    assert res_warm.records[1].mean_luma >= 135.0


def test_capture_session_image_dir_replay_and_resize(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_imgs"
    src_dir.mkdir()
    cv2.imwrite(str(src_dir / "img_1.png"), np.full((120, 160, 3), 100, dtype=np.uint8))
    cv2.imwrite(str(src_dir / "img_2.png"), np.full((240, 320, 3), 140, dtype=np.uint8))

    # Without resize, mixed resolutions must trigger ValueError
    cfg_strict = SessionCaptureConfig(
        session_id="replay_strict",
        out_dir=tmp_path / "out",
        source=src_dir,
        source_type="image_dir",
        interval_s=0.0,
        max_frames=2,
        width=320,
        height=240,
        resize_to_target=False,
        require_uniform_resolution=True,
    )
    with pytest.raises(ValueError, match="Non-uniform frame resolution"):
        capture_session(cfg_strict)

    # With resize_to_target=True, frames are normalized to 320x240
    cfg_resize = SessionCaptureConfig(
        session_id="replay_resized",
        out_dir=tmp_path / "out",
        source=src_dir,
        source_type="image_dir",
        interval_s=0.0,
        max_frames=2,
        width=320,
        height=240,
        resize_to_target=True,
        require_uniform_resolution=True,
    )
    res = capture_session(cfg_resize)
    assert res.frame_count == 2
    assert res.resolution == (320, 240)


def test_capture_session_validation_and_error_paths(tmp_path: Path) -> None:
    # Invalid session IDs
    for bad_id in ("", "../escape", "bad/id", "bad\\id"):
        with pytest.raises(ValueError):
            SessionCaptureConfig(session_id=bad_id, out_dir=tmp_path)

    with pytest.raises(ValueError, match="Invalid scenario"):
        SessionCaptureConfig(session_id="ok_id", scenario="Z")

    with pytest.raises(ValueError, match="interval_s"):
        SessionCaptureConfig(session_id="ok_id", interval_s=-0.1)

    with pytest.raises(ValueError, match="stopping criterion"):
        SessionCaptureConfig(session_id="ok_id", max_frames=None, duration_s=None)

    with pytest.raises(ValueError, match="lux_measured"):
        SessionCaptureConfig(session_id="ok_id", lux_measured=-10.0)
    with pytest.raises(ValueError, match="lux_measured"):
        SessionCaptureConfig(session_id="ok_id", lux_measured=float("nan"))
    with pytest.raises(ValueError, match="seed"):
        SessionCaptureConfig(session_id="ok_id", seed=-1)
    with pytest.raises(ValueError, match="warmup_frames"):
        SessionCaptureConfig(session_id="ok_id", warmup_frames=-2)

    # Failed capture cleans up incomplete session directory
    with pytest.raises(RuntimeError, match="Zero frames were captured"):
        capture_session(
            SessionCaptureConfig(session_id="empty_cam", out_dir=tmp_path, source=0, interval_s=0.0, max_frames=2),
            capture_factory=lambda _arg: _MockVideoCapture([], opened=True),
        )
    assert not (tmp_path / "empty_cam").exists()

    # Unreachable camera raises RuntimeError
    def _broken_factory(_arg):
        return _MockVideoCapture([], opened=False)

    with pytest.raises(RuntimeError, match="Unable to open"):
        capture_session(
            SessionCaptureConfig(session_id="broken_cam", out_dir=tmp_path, source=0, interval_s=0.0, max_frames=2),
            capture_factory=_broken_factory,
        )

    # Overwrite protection
    cfg = SessionCaptureConfig(session_id="dup_sess", out_dir=tmp_path, source="synthetic", interval_s=0.0, max_frames=2)
    capture_session(cfg)
    with pytest.raises(FileExistsError):
        capture_session(cfg)

    cfg_overwrite = SessionCaptureConfig(
        session_id="dup_sess", out_dir=tmp_path, source="synthetic", interval_s=0.0, max_frames=3, overwrite=True
    )
    res2 = capture_session(cfg_overwrite)
    assert res2.frame_count == 3


def test_capture_cli_smoke(tmp_path: Path) -> None:
    rc = capture_main(
        [
            "--session",
            "cli_sess_C",
            "--out",
            str(tmp_path),
            "--source",
            "synthetic",
            "--scenario",
            "C",
            "--lighting",
            "low",
            "--interval",
            "0",
            "--max-frames",
            "3",
            "--width",
            "320",
            "--height",
            "240",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_sess_C" / "session_meta.json").is_file()
    assert len(list((tmp_path / "cli_sess_C" / "frames").glob("*.jpg"))) == 3


# ---------------------------------------------------------------------------
# S05-C2: Session-Based YOLO Normalization & Anti-Leakage Split Tests
# ---------------------------------------------------------------------------


def test_end_to_end_capture_to_session_split_and_anti_leakage(tmp_path: Path) -> None:
    sessions_root = tmp_path / "raw_sessions"
    generate_demo_sessions_dataset(sessions_root, frames_per_session=4, seed=7)
    classes = load_classes(DEFAULT_CLASSES_PATH)

    samples = discover_session_samples(sessions_root, classes)
    assert len(samples) == 24  # 6 sessions x 4 frames

    yolo_out = tmp_path / "yolo_v0"
    res = build_yolo_dataset(
        samples,
        yolo_out,
        classes,
        train_ratio=0.65,
        val_ratio=0.175,
        test_ratio=0.175,
        seed=7,
    )

    assert res.verification.ok is True
    assert sum(res.split_counts.values()) == 24
    # Every split is non-empty and sessions are strictly disjoint
    assert all(res.split_counts[s] > 0 for s in ("train", "val", "test"))
    train_s = set(res.split_sessions["train"])
    val_s = set(res.split_sessions["val"])
    test_s = set(res.split_sessions["test"])
    assert not (train_s & val_s)
    assert not (train_s & test_s)
    assert not (val_s & test_s)
    assert len(train_s | val_s | test_s) == 6

    # data.yaml & 10% audit CSV generated properly
    yaml_text = res.data_yaml.read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "test: images/test" in yaml_text
    assert "0: product" in yaml_text
    assert "1: foreign_object" in yaml_text
    assert res.audit_count == 3  # ceil(24 * 0.10) = 3

    # Reproducibility check with identical seed
    yolo_out_2 = tmp_path / "yolo_v0_repro"
    res2 = build_yolo_dataset(samples, yolo_out_2, classes, train_ratio=0.65, val_ratio=0.175, test_ratio=0.175, seed=7)
    assert res2.split_sessions == res.split_sessions
    assert res2.split_counts == res.split_counts


def test_split_sessions_stratification_and_minimum_session_guard(tmp_path: Path) -> None:
    classes = load_classes(DEFAULT_CLASSES_PATH)
    # Create 9 sessions (3 each in A, B, C) -> every split should get all 3 scenarios
    sessions_root = tmp_path / "strat_sessions"
    for scen_idx, (scen, lit, occ) in enumerate([("A", "normal", "none"), ("B", "normal", "high"), ("C", "low", "none")]):
        for rep in range(3):
            capture_session(
                SessionCaptureConfig(
                    session_id=f"sess_{scen}_{rep}",
                    out_dir=sessions_root,
                    source="synthetic",
                    scenario=scen,
                    occlusion_level=occ,
                    lighting_level=lit,
                    interval_s=0.0,
                    max_frames=3,
                    width=160,
                    height=120,
                    emit_synthetic_labels=True,
                    seed=scen_idx * 1000 + rep * 50,
                )
            )
    samples = discover_session_samples(sessions_root, classes)
    assigned = split_sessions(samples, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=42)
    for split in ("train", "val", "test"):
        scens = {item.scenario for item in assigned[split]}
        assert scens == {"A", "B", "C"}, f"Split {split} missing scenarios: {scens}"

    # Fewer than 3 sessions for 3-way split must raise ValueError (never leak frames across splits)
    two_sessions = [s for s in samples if s.session_id in {"sess_A_0", "sess_B_0"}]
    with pytest.raises(ValueError, match="without data leakage"):
        split_sessions(two_sessions, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)


def test_shelf_prefix_and_uppercase_session_ids_and_skewed_stratification(tmp_path: Path) -> None:
    classes = load_classes(DEFAULT_CLASSES_PATH)
    sessions_root = tmp_path / "shelf_sessions"
    # Regression: session IDs containing 'shelf_<digits>' + uppercase must not trigger canonical_image_id collision
    specs = [
        ("Shelf_01_Morning", "A", 2),
        ("Shelf_02_Noon", "B", 2),
        ("Shelf_03_Night", "C", 12),
    ]
    for idx, (sid, scen, n_frames) in enumerate(specs):
        capture_session(
            SessionCaptureConfig(
                session_id=sid,
                out_dir=sessions_root,
                source="synthetic",
                scenario=scen,
                interval_s=0.0,
                max_frames=n_frames,
                width=160,
                height=120,
                emit_synthetic_labels=True,
                seed=100 + idx,
            )
        )
    samples = discover_session_samples(sessions_root, classes)
    res = build_yolo_dataset(
        samples,
        tmp_path / "yolo_shelf_ids",
        classes,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert res.verification.ok is True
    # Largest session (Shelf_03_Night, 12 frames) must go to train rather than test
    assert "Shelf_03_Night" in res.split_sessions["train"]
    assert res.split_counts["train"] == 12


def test_verify_yolo_split_catches_non_uniform_resolution_and_frame_path_manifest(tmp_path: Path) -> None:
    classes = load_classes(DEFAULT_CLASSES_PATH)
    img_dir = tmp_path / "imgs"
    lbl_dir = tmp_path / "lbls"
    img_dir.mkdir()
    lbl_dir.mkdir()

    # Build a manifest using dataset_spec.md's `frame_path` column instead of `file_name`
    rows = []
    for idx, sid in enumerate(["sess_1", "sess_2", "sess_3"]):
        fname = f"obs_{idx}.jpg"
        canvas = np.full((120, 160, 3), 40 + idx * 50, dtype=np.uint8)
        cv2.imwrite(str(img_dir / fname), canvas)
        (lbl_dir / f"obs_{idx}.txt").write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")
        rows.append({"session_id": sid, "frame_path": f"data/raw/frames/{fname}", "scenario": "A"})

    manifest_csv = tmp_path / "multimodal_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "frame_path", "scenario"])
        w.writeheader()
        w.writerows(rows)

    samples = discover_manifest_samples(img_dir, lbl_dir, manifest_csv, classes)
    yolo_out = tmp_path / "yolo_out"
    res = build_yolo_dataset(samples, yolo_out, classes, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=3)
    assert res.verification.ok is True

    # Tamper one validation image to a different resolution -> verify_yolo_split must catch it
    val_img = next((yolo_out / "images" / "val").glob("*.jpg"))
    cv2.imwrite(str(val_img), np.full((240, 320, 3), 99, dtype=np.uint8))
    rep_res = verify_yolo_split(yolo_out, classes, require_uniform_resolution=True)
    assert rep_res.ok is False
    assert any("Non-uniform image resolution" in e for e in rep_res.errors)


def test_discover_manifest_samples_and_empty_negative_labels(tmp_path: Path) -> None:
    classes = load_classes(DEFAULT_CLASSES_PATH)
    img_dir = tmp_path / "flat_imgs"
    lbl_dir = tmp_path / "flat_lbls"
    img_dir.mkdir()
    lbl_dir.mkdir()

    rows = []
    for idx, sid in enumerate(["s1", "s1", "s2", "s3"]):
        name = f"frame_{idx}.jpg"
        canvas = np.full((120, 160, 3), 30 + idx * 45, dtype=np.uint8)
        cv2.imwrite(str(img_dir / name), canvas)
        # Empty shelf negative label for frame_0, valid box for others
        lbl_text = "" if idx == 0 else "0 0.500000 0.500000 0.200000 0.300000\n"
        (lbl_dir / f"frame_{idx}.txt").write_text(lbl_text, encoding="utf-8")
        rows.append({"session_id": sid, "file_name": name, "scenario": "A" if sid != "s3" else "C"})

    manifest_csv = tmp_path / "manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "file_name", "scenario"])
        w.writeheader()
        w.writerows(rows)

    samples = discover_manifest_samples(img_dir, lbl_dir, manifest_csv, classes)
    assert len(samples) == 4
    res = build_yolo_dataset(samples, tmp_path / "out_yolo", classes, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=1)
    assert res.verification.ok is True


def test_verify_yolo_split_catches_session_leakage_and_duplicate_sha256(tmp_path: Path) -> None:
    classes = load_classes(DEFAULT_CLASSES_PATH)
    sessions_root = tmp_path / "sessions"
    generate_demo_sessions_dataset(sessions_root, frames_per_session=3, seed=99)
    samples = discover_session_samples(sessions_root, classes)
    yolo_out = tmp_path / "yolo"
    res = build_yolo_dataset(samples, yolo_out, classes, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=99)
    assert verify_yolo_split(yolo_out, classes).ok is True

    # 1) Inject duplicate image bytes from train into test -> SHA-256 leakage must be flagged
    train_imgs = sorted((yolo_out / "images" / "train").glob("*.jpg"))
    test_imgs = sorted((yolo_out / "images" / "test").glob("*.jpg"))
    shutil.copy2(train_imgs[0], test_imgs[0])
    rep_dup = verify_yolo_split(yolo_out, classes, allow_duplicate_hashes=False)
    assert rep_dup.ok is False
    assert rep_dup.duplicate_hashes_across_splits
    assert any("Duplicate image content" in e for e in rep_dup.errors)

    # 2) Corrupt split_manifest.csv to simulate same session_id in train and val
    manifest_lines = res.manifest_csv.read_text(encoding="utf-8-sig").splitlines()
    # Replace one val row's session_id with train session_id
    train_sid = res.split_sessions["train"][0]
    val_sid = res.split_sessions["val"][0]
    patched = [manifest_lines[0]]
    replaced = False
    for line in manifest_lines[1:]:
        if f",{val_sid},val," in line and not replaced:
            patched.append(line.replace(f",{val_sid},val,", f",{train_sid},val,"))
            replaced = True
        else:
            patched.append(line)
    res.manifest_csv.write_text("\n".join(patched) + "\n", encoding="utf-8-sig")
    rep_leak = verify_yolo_split(yolo_out, classes, allow_duplicate_hashes=True)
    assert rep_leak.ok is False
    assert any("Session data leakage" in e for e in rep_leak.errors)


def test_yolo_label_validation_rejects_malformed_and_oob(tmp_path: Path) -> None:
    bad_lbl = tmp_path / "bad.txt"
    bad_lbl.write_text("0 0.95 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds normalized image bounds"):
        parse_and_validate_yolo_file(bad_lbl, num_classes=2)

    bad_cls = tmp_path / "bad_cls.txt"
    bad_cls.write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of range"):
        parse_and_validate_yolo_file(bad_cls, num_classes=2)


def test_dataset_split_cli_demo_mode(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_yolo"
    rc = split_main(["--demo", "--out", str(out_dir), "--seed", "11"])
    assert rc == 0
    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "split_report.json").is_file()
    report = json.loads((out_dir / "split_report.json").read_text(encoding="utf-8"))
    assert report["leakage_check_passed"] is True
    assert report["total_samples"] == 24


# ---------------------------------------------------------------------------
# S05-R1, S05-R2, S05-W1: Documentation & Relative Link Integrity Checks
# ---------------------------------------------------------------------------


def test_sprint05_documentation_deliverables_and_relative_links() -> None:
    r1 = ROOT / "docs" / "label_qc_and_data_leakage_note.md"
    r2 = ROOT / "docs" / "retail_datasets_comparison_note.md"
    w1 = ROOT / "thesis" / "manuscript" / "chapter3_dataset_design_draft.md"

    for doc_path in (r1, r2, w1):
        assert doc_path.is_file(), f"Missing deliverable document: {doc_path}"
        content = doc_path.read_text(encoding="utf-8")
        assert "file:///" not in content.lower(), f"Absolute file:/// link found in {doc_path}"
        assert "c:\\users" not in content.lower(), f"Local Windows path found in {doc_path}"

        # Verify every markdown relative link resolves to an existing file in the repo
        for target in re.findall(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)", content):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc_path.parent / target).resolve()
            assert resolved.exists(), f"Broken relative markdown link {target!r} in {doc_path}"

    r1_txt = r1.read_text(encoding="utf-8")
    assert "Data Leakage" in r1_txt and "10%" in r1_txt and "session_id" in r1_txt

    r2_txt = r2.read_text(encoding="utf-8")
    assert "RP2K" in r2_txt and "SKU-110K" in r2_txt and "RPC" in r2_txt

    w1_txt = w1.read_text(encoding="utf-8")
    for scenario_marker in ("| **A** |", "| **B** |", "| **C** |", "| **D** |", "| **E** |", "| **F** |"):
        assert scenario_marker in w1_txt, f"Missing scenario {scenario_marker} in {w1}"
