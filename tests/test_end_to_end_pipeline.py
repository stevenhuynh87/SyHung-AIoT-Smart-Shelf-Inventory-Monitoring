"""End-to-End Integration & Codebase Immutability Verification (`tests/test_end_to_end_pipeline.py`)."""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from dashboard.mqtt_ingest import ReplayWeightSource
from dashboard.twin_state import DigitalTwinController
from fusion.metrics import evaluate_counting
from vision.slot_stream import FrameSource, ShelfSlotLayout, SlotStreamMonitor


def test_end_to_end_vision_to_fusion_to_digital_twin_and_metrics(tmp_path: Path) -> None:
    """Full R1 -> R2 -> R3 -> R4 pipeline verification using offline synthetic image directory."""
    img_dir = tmp_path / "e2e_frames"
    img_dir.mkdir()
    for i in range(8):
        canvas = np.full((360, 600, 3), 40 + i * 5, dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"frame_{i:02d}.jpg"), canvas)

    frame_src = FrameSource(source=img_dir, source_type="image_dir", loop=True)
    layout = ShelfSlotLayout.horizontal_grid(shelf_id="shelf_01", num_slots=3)
    monitor = SlotStreamMonitor(layout=layout, frame_source=frame_src)

    pkt_analysis = monitor.step_stream(tier=1)
    assert pkt_analysis is not None
    assert len(pkt_analysis.slots) == 3
    frame_src.close()

    # Run all 8 scenarios through DigitalTwinController and evaluate against ground truth
    ctrl = DigitalTwinController(
        shelf_id="shelf_01",
        num_slots=3,
        unit_weight_g=350.0,
        jsonl_path=tmp_path / "e2e_twin.jsonl",
    )
    snaps = ctrl.run_demo_sequence()
    assert len(snaps) == len(ReplayWeightSource.SCENARIO_KEYS)

    # Expected ground-truth shelf counts for the 8 scenarios:
    # normal=4, occlusion_tier2=5, severe_occlusion=5, hand_leaning=3,
    # foreign_object=3, slot_conflict=5 ([2,2,1]), low_stock=1, stock_out=0
    gt_counts = [4, 5, 5, 3, 3, 5, 1, 0]
    pred_counts = [s.fusion_snapshot.total_final_count for s in snaps]

    metrics = evaluate_counting(gt_counts, pred_counts, as_percentage=True)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["exact_accuracy"] == pytest.approx(100.0)


def test_r5_existing_tracked_files_remain_unmodified() -> None:
    """Verify R5 Immutability Constraint: no tracked files in vision/, fusion/, firmware/, dashboard/, tests/ are modified."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", "vision", "fusion", "firmware", "dashboard", "tests"],
        capture_output=True,
        text=True,
        check=True,
    )
    modified = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert modified == [], f"Pre-existing tracked files were modified: {modified}"
