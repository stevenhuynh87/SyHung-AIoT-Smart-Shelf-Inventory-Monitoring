"""Unit tests for R2 Agent Fusion — Disagreement-Aware Slot Fusion Engine (`fusion/slot_fusion.py`)."""

from __future__ import annotations

import pytest

from fusion.disagreement_fusion import FusionConfig
from fusion.schemas import (
    DetectionBox,
    DisagreementType,
    ShelfStatus,
    VisionEstimate,
    WeightReading,
)
from fusion.slot_fusion import (
    DisagreementAwareSlotFusionEngine,
    SlotConfig,
    SlotVisionInput,
)


def _make_3_slot_engine() -> DisagreementAwareSlotFusionEngine:
    slots = (
        SlotConfig(slot_id="slot_1", roi_xyxy=(0.0, 0.0, 1.0 / 3.0, 1.0), unit_weight_g=350.0),
        SlotConfig(slot_id="slot_2", roi_xyxy=(1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0), unit_weight_g=350.0),
        SlotConfig(slot_id="slot_3", roi_xyxy=(2.0 / 3.0, 0.0, 1.0, 1.0), unit_weight_g=350.0),
    )
    return DisagreementAwareSlotFusionEngine(
        slots=slots,
        fusion_config=FusionConfig(unit_weight_g=350.0, low_stock_threshold=2),
        shelf_id="shelf_01",
    )


def test_assign_boxes_to_slots_uses_compute_iou_matrix() -> None:
    engine = _make_3_slot_engine()
    est = VisionEstimate(
        shelf_id="shelf_01",
        count=3,
        mean_conf=0.88,
        boxes=(
            DetectionBox(20, 50, 120, 250, 0.90, 0, "product"),   # slot_1
            DetectionBox(240, 50, 330, 250, 0.85, 0, "product"),  # slot_2
            DetectionBox(450, 50, 560, 250, 0.89, 0, "product"),  # slot_3
        ),
    )
    assigned = engine.assign_boxes_to_slots(est, frame_width=600, frame_height=300)
    assert assigned["slot_1"].count == 1
    assert assigned["slot_2"].count == 1
    assert assigned["slot_3"].count == 1


def test_per_slot_agreement_and_red_conflict_resolution() -> None:
    engine = _make_3_slot_engine()

    # 1. All 3 slots agree (counts = [2, 1, 1], total = 4 cans = 1400g)
    inputs_ok = [
        SlotVisionInput(slot_id="slot_1", count=2, confidence=0.91),
        SlotVisionInput(slot_id="slot_2", count=1, confidence=0.89),
        SlotVisionInput(slot_id="slot_3", count=1, confidence=0.90),
    ]
    slot_w_ok = {
        "slot_1": WeightReading(filtered_grams=700.0, std_grams=1.0, is_settled=True),
        "slot_2": WeightReading(filtered_grams=350.0, std_grams=1.0, is_settled=True),
        "slot_3": WeightReading(filtered_grams=350.0, std_grams=1.0, is_settled=True),
    }
    snap_ok = engine.fuse_frame(
        slot_inputs=inputs_ok,
        shelf_weight=WeightReading(filtered_grams=1400.0, std_grams=1.1, is_settled=True),
        slot_weights=slot_w_ok,
    )
    assert snap_ok.has_conflict is False
    assert snap_ok.alert_level == "NONE"
    assert snap_ok.total_final_count == 4
    assert snap_ok.disagreement_type == DisagreementType.AGREEMENT

    # 2. Severe occlusion conflict on slot_2 (Vision=1 with low C_v=0.60, Weight=2 @ 700g) -> RED alert
    inputs_occ = [
        SlotVisionInput(slot_id="slot_1", count=2, confidence=0.91),
        SlotVisionInput(slot_id="slot_2", count=1, confidence=0.60),
        SlotVisionInput(slot_id="slot_3", count=1, confidence=0.90),
    ]
    slot_w_conflict = {
        "slot_1": WeightReading(filtered_grams=700.0, std_grams=1.0, is_settled=True),
        "slot_2": WeightReading(filtered_grams=700.0, std_grams=1.0, is_settled=True),
        "slot_3": WeightReading(filtered_grams=350.0, std_grams=1.0, is_settled=True),
    }
    snap_conflict = engine.fuse_frame(
        slot_inputs=inputs_occ,
        shelf_weight=WeightReading(filtered_grams=1750.0, std_grams=1.2, is_settled=True),
        slot_weights=slot_w_conflict,
    )
    assert snap_conflict.has_conflict is True
    assert snap_conflict.alert_level == "RED"
    assert snap_conflict.shelf_status == ShelfStatus.ALERT
    slot2_res = next(r for r in snap_conflict.slot_results if r.slot_id == "slot_2")
    assert slot2_res.is_conflict is True
    assert slot2_res.alert_level == "RED"
    assert slot2_res.disagreement_type == DisagreementType.VISION_OCCLUSION_SUSPECTED
    assert slot2_res.final_count == 2


def test_single_loadcell_aggregate_attribution_and_sequence_evaluation() -> None:
    engine = _make_3_slot_engine()

    # Single loadcell reports 5 cans (1750g) while slots see [2, 1, 1] = 4 cans,
    # with slot_2 having the lowest vision confidence (0.62) -> conflict attributed to slot_2
    inputs = [
        SlotVisionInput(slot_id="slot_1", count=2, confidence=0.92),
        SlotVisionInput(slot_id="slot_2", count=1, confidence=0.62),
        SlotVisionInput(slot_id="slot_3", count=1, confidence=0.91),
    ]
    snap1 = engine.fuse_frame(
        slot_inputs=inputs,
        shelf_weight=WeightReading(filtered_grams=1750.0, std_grams=1.0, is_settled=True),
    )
    assert snap1.has_conflict is True
    assert snap1.total_final_count == 5
    slot2 = next(r for r in snap1.slot_results if r.slot_id == "slot_2")
    assert slot2.is_conflict is True

    # Follow with an agreement frame (4 cans = 1400g)
    snap2 = engine.fuse_frame(
        slot_inputs=inputs,
        shelf_weight=WeightReading(filtered_grams=1400.0, std_grams=1.0, is_settled=True),
    )
    assert snap2.has_conflict is False
    assert snap2.total_final_count == 4

    eval_report = engine.evaluate_fusion_sequence(
        snapshots=[snap1, snap2],
        gt_counts=[5, 4],
        gt_conflicts=[True, False],
    )
    assert eval_report["fused"]["mae"] == pytest.approx(0.0)
    assert eval_report["conflict_metrics"]["f1"] == pytest.approx(1.0)
