"""Tests for Sprint 04 deliverables: 4-phase FSM, CUSUM, Hysteresis/Debounce, and SKU profiler."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from fusion.weight_estimator import WeightSignalFilter
from fusion.weight_state_machine import (
    CusumChangeDetector,
    ScaleState,
    WeightEventStateMachine,
    WeightEventType,
    WeightStateMachineConfig,
)
from scripts.measure_sku_weights import (
    compute_sku_statistics,
    generate_demo_sku_samples,
    main as measure_sku_main,
)


def test_fsm_four_phase_transition_and_debounce_reset() -> None:
    cfg = WeightStateMachineConfig(
        disturb_delta_g=20.0,
        hysteresis_quiet_g=8.0,
        settle_std_threshold_g=5.0,
        settle_duration_s=2.0,
        min_event_delta_g=30.0,
    )
    fsm = WeightEventStateMachine(config=cfg, initial_baseline_g=0.0)

    # 1. Start at IDLE (initial sample)
    s0 = fsm.update(0.0, 0.0, 0.2)
    assert s0.state == ScaleState.IDLE

    # 2. Small noise (10g < disturb_delta_g=20g and < cusum_h_g=35g) stays IDLE (Hysteresis)
    s1 = fsm.update(0.15, 10.0, 0.5)
    assert s1.state == ScaleState.IDLE

    # 3. Put a 355g can -> jumps to DISTURBED
    s2 = fsm.update(0.30, 355.0, 12.0)
    assert s2.state == ScaleState.DISTURBED
    assert s2.event == WeightEventType.NONE

    # 4. Settles below hysteresis_quiet_g -> enters SETTLING at t=1.0
    s3 = fsm.update(1.00, 355.0, 1.0)
    assert s3.state == ScaleState.SETTLING

    # 5. At t=2.2 (only 1.2s < 2.0s), a hand bump interrupts settling -> resets to DISTURBED
    s4 = fsm.update(2.20, 380.0, 8.0)
    assert s4.state == ScaleState.DISTURBED
    assert s4.event == WeightEventType.NONE

    # 6. Drop back from 380 -> 355 still has step_delta=25g > 8g (stays DISTURBED), next sample settles -> SETTLING
    s5_drop = fsm.update(2.35, 355.0, 1.2)
    assert s5_drop.state == ScaleState.DISTURBED
    s5 = fsm.update(2.50, 355.0, 1.0)
    assert s5.state == ScaleState.SETTLING

    # 7. Still settling at t=4.40 (1.9s < 2.0s)
    s6 = fsm.update(4.40, 355.5, 0.8)
    assert s6.state == ScaleState.SETTLING
    assert s6.event == WeightEventType.NONE

    # 8. Crosses 2.0s debounce at t=4.55 -> STABLE + emits RESTOCK
    s7 = fsm.update(4.55, 355.0, 0.5)
    assert s7.state == ScaleState.STABLE
    assert s7.event == WeightEventType.RESTOCK
    assert s7.event_delta_g == pytest.approx(355.0, abs=1.0)

    # 9. Next quiet tick returns to IDLE with updated baseline
    s8 = fsm.update(4.70, 355.0, 0.4)
    assert s8.state == ScaleState.IDLE
    assert s8.baseline_grams == pytest.approx(355.0, abs=1.0)


def test_cusum_detects_gradual_small_pickup_and_restock() -> None:
    cusum = CusumChangeDetector(k_g=8.0, h_g=35.0, baseline_g=500.0)
    # Small white noise around 500g should not trigger
    for val in [502.0, 498.0, 504.0, 497.0, 501.0]:
        hit, ev, _, _ = cusum.update(val)
        assert hit is False
        assert ev == WeightEventType.NONE

    # Small -25g shift sustained over 3 samples accumulates past h=35g
    hits = [cusum.update(475.0) for _ in range(3)]
    assert hits[-1][0] is True
    assert hits[-1][1] == WeightEventType.PICKUP


def test_sprint04_dod_50_pickup_restock_events_exceeds_95_percent_accuracy() -> None:
    """Verify Sprint 04 DoD: >=95% detection accuracy across 50 simulated pickup/restock events."""
    rng = np.random.default_rng(2026)
    sku_weights = [82.0, 198.0, 355.0, 522.0]
    dt = 0.15  # 150ms sample interval matching ESP32 firmware

    for mode in ("fixed", "hybrid"):
        filt = WeightSignalFilter(median_window=5, mean_window=5, settle_std_threshold_g=5.0)
        cfg = WeightStateMachineConfig(settle_duration_s=2.0, detection_mode=mode)
        fsm = WeightEventStateMachine(config=cfg, initial_baseline_g=0.0)

        t = 0.0
        current_true_w = 0.0
        expected_events: list[WeightEventType] = []
        detected_events: list[WeightEventType] = []

        # Warm-up 10 idle samples
        for _ in range(10):
            reading = filt.update(rng.normal(0.0, 0.8))
            fsm.update(t, reading.filtered_grams, reading.std_grams)
            t += dt

        for i in range(50):
            w_item = sku_weights[i % len(sku_weights)]
            # Alternate RESTOCK (when low) and PICKUP (when loaded)
            if current_true_w < w_item or (i % 2 == 0):
                action = WeightEventType.RESTOCK
                target_w = current_true_w + w_item
            else:
                action = WeightEventType.PICKUP
                target_w = current_true_w - w_item

            expected_events.append(action)
            step_detected: list[WeightEventType] = []

            # 4 samples of transient hand/vibration oscillation (~0.6s)
            for k in range(4):
                transient = target_w + (60.0 if k % 2 == 0 else -40.0) + rng.normal(0.0, 3.0)
                reading = filt.update(max(0.0, transient))
                out = fsm.update(t, reading.filtered_grams, reading.std_grams)
                if out.event != WeightEventType.NONE:
                    step_detected.append(out.event)
                t += dt

            # 22 samples settled at target_w (~3.3s > 2.0s debounce)
            for _ in range(22):
                reading = filt.update(max(0.0, target_w + rng.normal(0.0, 0.9)))
                out = fsm.update(t, reading.filtered_grams, reading.std_grams)
                if out.event != WeightEventType.NONE:
                    step_detected.append(out.event)
                t += dt

            detected_events.append(step_detected[-1] if len(step_detected) == 1 else WeightEventType.NONE)
            current_true_w = target_w

        correct = sum(1 for exp, det in zip(expected_events, detected_events) if exp == det)
        accuracy = correct / len(expected_events)
        assert accuracy >= 0.95, f"Mode {mode} achieved {accuracy:.2%}, expected >= 95%"


def test_sku_weight_profiler_and_cli(tmp_path: Path) -> None:
    df = generate_demo_sku_samples(samples_per_sku=32, seed=7)
    stats = compute_sku_statistics(df)
    assert len(stats) == 5
    assert all(s.sample_count == 32 and s.meets_min_30 for s in stats)

    out_csv = tmp_path / "sku_stats.csv"
    out_md = tmp_path / "sku_stats.md"
    out_png = tmp_path / "sku_dist.png"
    rc = measure_sku_main(
        [
            "--demo",
            "--samples",
            "35",
            "--output-csv",
            str(out_csv),
            "--output-md",
            str(out_md),
            "--output-png",
            str(out_png),
        ]
    )
    assert rc == 0
    assert out_csv.exists()
    assert out_md.exists()
    assert out_png.exists()
