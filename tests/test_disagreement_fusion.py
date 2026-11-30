"""Unit tests for Disagreement-Aware Vision and Weight Sensor Fusion (`fusion/`)."""

from __future__ import annotations

import pytest

from fusion.disagreement_fusion import DisagreementFusionEngine, FusionConfig
from fusion.metrics import evaluate_counting
from fusion.pipeline_service import SmartShelfPipeline
from fusion.schemas import (
    AlertType,
    DetectionBox,
    DisagreementType,
    FusionDecision,
    ShelfStatus,
    VisionEstimate,
    WeightReading,
)
from fusion.weight_estimator import WeightCountEstimator, WeightSignalFilter


def test_weight_signal_filter_rejects_spike_and_settles() -> None:
    flt = WeightSignalFilter(
        median_window=5,
        mean_window=3,
        settle_std_threshold_g=4.0,
        min_settled_samples=2,
    )
    # Initial samples around 700g (2 cans)
    r1 = flt.update(700.0)
    assert not r1.is_settled

    # Inject a single huge ADC spike (2500g) followed by stable 700g readings
    flt.update(2500.0)
    flt.update(701.0)
    flt.update(699.5)
    r5 = flt.update(700.2)
    r6 = flt.update(700.0)

    # Median filter must suppress the 2500g single-sample spike
    assert abs(r6.filtered_grams - 700.0) < 2.0
    assert r6.is_settled is True
    assert r6.std_grams <= 4.0


def test_weight_count_estimator_multiples_and_anomalies() -> None:
    est = WeightCountEstimator(unit_weight_g=350.0, zero_deadband_g=30.0, max_residual_ratio=0.22)

    # Deadband -> 0 count
    zero_res = est.estimate(WeightReading(filtered_grams=12.0, std_grams=0.5, is_settled=True))
    assert zero_res.estimated_count == 0
    assert zero_res.net_grams == 0.0
    assert not zero_res.is_anomalous_multiple

    # Clean 3-can reading (1051g)
    three_res = est.estimate(WeightReading(filtered_grams=1051.0, std_grams=1.0, is_settled=True))
    assert three_res.estimated_count == 3
    assert three_res.residual_ratio < 0.05
    assert three_res.confidence > 0.85
    assert not three_res.is_anomalous_multiple

    # Anomalous weight: 3 cans (1050g) + 165g phone = 1215g (residual = 165/350 = 0.471)
    anom_res = est.estimate(WeightReading(filtered_grams=1215.0, std_grams=1.0, is_settled=True))
    assert anom_res.is_anomalous_multiple is True
    assert anom_res.residual_ratio > 0.40
    assert anom_res.confidence < 0.50


def test_fusion_fast_agreement_skips_tier2() -> None:
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0))
    tier2_called = False

    def _tier2_cb() -> VisionEstimate:
        nonlocal tier2_called
        tier2_called = True
        return VisionEstimate(count=4, mean_conf=0.95, tier=2)

    v1 = VisionEstimate(count=4, mean_conf=0.88, tier=1)
    w = WeightReading(filtered_grams=1400.5, std_grams=1.1, is_settled=True)
    dec = engine.fuse(vision=v1, weight=w, re_infer_fn=_tier2_cb)

    assert tier2_called is False
    assert dec.verification_triggered is False
    assert dec.active_tier == 1
    assert dec.final_count == 4
    assert dec.disagreement_type == DisagreementType.AGREEMENT
    assert dec.shelf_status == ShelfStatus.NORMAL


def test_fusion_triggers_tier2_and_recovers_occluded_product() -> None:
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0))
    tier2_calls = 0

    def _tier2_cb() -> VisionEstimate:
        nonlocal tier2_calls
        tier2_calls += 1
        return VisionEstimate(count=5, mean_conf=0.91, tier=2)

    # Tier-1 sees only 4 cans while loadcell measures 5 cans (1750g)
    v1 = VisionEstimate(count=4, mean_conf=0.82, tier=1)
    w = WeightReading(filtered_grams=1750.0, std_grams=1.2, is_settled=True)
    dec = engine.fuse(vision=v1, weight=w, re_infer_fn=_tier2_cb)

    assert tier2_calls == 1
    assert dec.verification_triggered is True
    assert dec.active_tier == 2
    assert dec.vision_count == 5
    assert dec.weight_count == 5
    assert dec.final_count == 5
    assert dec.disagreement_type == DisagreementType.AGREEMENT


def test_fusion_severe_occlusion_compensated_by_settled_weight() -> None:
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0))
    # Even after Tier-2, 1 can is 100% hidden behind front row (Vision=4, Weight=5 @ 1750g)
    v1 = VisionEstimate(count=4, mean_conf=0.72, tier=1)
    v2 = VisionEstimate(count=4, mean_conf=0.75, tier=2)
    w = WeightReading(filtered_grams=1750.0, std_grams=1.0, is_settled=True)

    dec = engine.fuse(vision=v1, weight=w, re_infer_fn=lambda: v2)
    assert dec.verification_triggered is True
    assert dec.disagreement_type == DisagreementType.VISION_OCCLUSION_SUSPECTED
    assert dec.final_count == 5
    assert any(a.alert_type == AlertType.DISAGREEMENT_ALERT for a in dec.alerts)


def test_fusion_rejects_unstable_hand_leaning_and_foreign_object() -> None:
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0))

    # 1. Hand leaning (unsettled weight spike to 1900g while 3 cans on shelf)
    v_lean = VisionEstimate(count=3, mean_conf=0.89, tier=1)
    w_lean = WeightReading(filtered_grams=1900.0, std_grams=19.5, is_settled=False)
    dec_lean = engine.fuse(vision=v_lean, weight=w_lean)
    assert dec_lean.disagreement_type == DisagreementType.WEIGHT_UNSTABLE
    assert dec_lean.final_count == 3
    assert any(a.alert_type == AlertType.WEIGHT_ANOMALY for a in dec_lean.alerts)

    # 2. Foreign object (3 cans + 165g smartphone = 1215g + foreign_object_count=1)
    v_for = VisionEstimate(count=3, mean_conf=0.87, foreign_object_count=1, tier=1)
    w_for = WeightReading(filtered_grams=1215.0, std_grams=1.2, is_settled=True)
    dec_for = engine.fuse(vision=v_for, weight=w_for)
    assert dec_for.disagreement_type == DisagreementType.FOREIGN_OBJECT_OR_LEANING
    assert dec_for.final_count == 3
    assert any(a.alert_type == AlertType.FOREIGN_OBJECT for a in dec_for.alerts)


def test_fusion_events_and_stock_alerts_and_serialization() -> None:
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0, low_stock_threshold=2))

    # Step 1: 3 cans -> NORMAL
    d1 = engine.fuse(
        VisionEstimate(count=3, mean_conf=0.90),
        WeightReading(filtered_grams=1050.0, std_grams=1.0, is_settled=True),
    )
    assert d1.event_type == "IDLE"
    assert d1.shelf_status == ShelfStatus.NORMAL

    # Step 2: Pickup 2 cans -> 1 can remaining -> TAKE + LOW_STOCK
    d2 = engine.fuse(
        VisionEstimate(count=1, mean_conf=0.92),
        WeightReading(filtered_grams=350.0, std_grams=1.0, is_settled=True),
    )
    assert d2.event_type == "TAKE"
    assert d2.delta_count == -2
    assert d2.shelf_status == ShelfStatus.LOW_STOCK
    assert any(a.alert_type == AlertType.LOW_STOCK for a in d2.alerts)

    # Step 3: Pickup last can -> 0 cans -> STOCK_OUT
    d3 = engine.fuse(
        VisionEstimate(count=0, mean_conf=0.0),
        WeightReading(filtered_grams=1.5, std_grams=0.4, is_settled=True),
    )
    assert d3.event_type == "TAKE"
    assert d3.final_count == 0
    assert d3.shelf_status == ShelfStatus.STOCK_OUT
    assert any(a.alert_type == AlertType.STOCK_OUT for a in d3.alerts)

    # Step 4: Restock 4 cans -> RESTOCK
    d4 = engine.fuse(
        VisionEstimate(
            count=4,
            mean_conf=0.91,
            boxes=(DetectionBox(10, 10, 50, 100, 0.91, 0, "product"),),
        ),
        WeightReading(filtered_grams=1400.0, std_grams=1.0, is_settled=True),
    )
    assert d4.event_type == "RESTOCK"
    assert d4.delta_count == 4

    # Round-trip dict serialization check
    restored = FusionDecision.from_dict(d4.to_dict())
    assert restored == d4


def test_disagreement_fusion_outperforms_single_modality_on_mixed_sequence() -> None:
    """Verify RQ1 & RQ2: Disagreement-Aware Fusion reduces MAE vs Vision-only and Weight-only."""
    engine = DisagreementFusionEngine(FusionConfig(unit_weight_g=350.0))

    # 5-step ground truth sequence:
    # 1. Normal (4 cans)
    # 2. Tier-2 recoverable occlusion (5 cans, Tier-1 sees 4, Tier-2 sees 5)
    # 3. Severe occlusion (5 cans, Vision sees 4, Weight sees 5)
    # 4. Hand leaning spike (3 cans, Vision sees 3, Weight spikes to 1900g ~ 5 cans unsettled)
    # 5. Foreign object (3 cans + 165g phone, Vision sees 3 + 1 foreign, Weight = 1215g)
    gt_counts = [4, 5, 5, 3, 3]
    v_tier1_counts: list[int] = []
    w_raw_counts: list[int] = []
    fused_counts: list[int] = []

    scenarios = [
        (
            VisionEstimate(count=4, mean_conf=0.88, tier=1),
            VisionEstimate(count=4, mean_conf=0.92, tier=2),
            WeightReading(filtered_grams=1400.0, std_grams=1.0, is_settled=True),
        ),
        (
            VisionEstimate(count=4, mean_conf=0.80, tier=1),
            VisionEstimate(count=5, mean_conf=0.91, tier=2),
            WeightReading(filtered_grams=1750.0, std_grams=1.1, is_settled=True),
        ),
        (
            VisionEstimate(count=4, mean_conf=0.72, tier=1),
            VisionEstimate(count=4, mean_conf=0.75, tier=2),
            WeightReading(filtered_grams=1750.0, std_grams=0.9, is_settled=True),
        ),
        (
            VisionEstimate(count=3, mean_conf=0.89, tier=1),
            VisionEstimate(count=3, mean_conf=0.91, tier=2),
            WeightReading(filtered_grams=1750.0, std_grams=18.0, is_settled=False),
        ),
        (
            VisionEstimate(count=3, mean_conf=0.86, foreign_object_count=1, tier=1),
            VisionEstimate(count=3, mean_conf=0.90, foreign_object_count=1, tier=2),
            WeightReading(filtered_grams=1215.0, std_grams=1.2, is_settled=True),
        ),
    ]

    for v1, v2, w in scenarios:
        v_tier1_counts.append(v1.count)
        w_raw_counts.append(int(round(w.filtered_grams / 350.0)))
        dec = engine.fuse(vision=v1, weight=w, re_infer_fn=lambda v2_ref=v2: v2_ref)
        fused_counts.append(dec.final_count)

    vision_metrics = evaluate_counting(gt_counts, v_tier1_counts, as_percentage=True)
    weight_metrics = evaluate_counting(gt_counts, w_raw_counts, as_percentage=True)
    fusion_metrics = evaluate_counting(gt_counts, fused_counts, as_percentage=True)

    assert fusion_metrics["mae"] == pytest.approx(0.0)
    assert fusion_metrics["exact_accuracy"] == pytest.approx(100.0)
    assert fusion_metrics["mae"] < vision_metrics["mae"]
    assert fusion_metrics["mae"] < weight_metrics["mae"]


def test_event_triggered_pipeline_saves_redundant_vision_calls() -> None:
    pipeline = SmartShelfPipeline(weight_trigger_delta_g=75.0)
    payload_str = (
        '{"shelf_id":"shelf_01","raw_grams":1050.2,"filtered_grams":1050.0,'
        '"std_grams":1.1,"is_settled":true,"sensor_online":true}'
    )
    reading = SmartShelfPipeline.parse_mqtt_weight_payload(payload_str)
    assert reading.shelf_id == "shelf_01"

    v_calls = 0

    def _v1() -> VisionEstimate:
        nonlocal v_calls
        v_calls += 1
        return VisionEstimate(count=3, mean_conf=0.90, tier=1)

    # First step triggers vision
    pipeline.step(reading, tier1_vision_fn=_v1)
    # Next 3 steps have tiny weight fluctuation (< 75g) -> must skip vision inference
    for g in (1051.0, 1049.2, 1050.5):
        w_idle = WeightReading(filtered_grams=g, std_grams=1.0, is_settled=True)
        pipeline.step(w_idle, tier1_vision_fn=_v1)

    assert v_calls == 1
    assert pipeline.stats.total_weight_samples == 4
    assert pipeline.stats.skipped_idle_frames == 3
    assert pipeline.stats.vision_reduction_ratio == pytest.approx(0.75)
