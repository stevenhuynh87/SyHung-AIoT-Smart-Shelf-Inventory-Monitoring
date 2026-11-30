"""Unit tests for Sprint 03-C3/H2/H3 scripts (`plot_serial_weight.py` & `evaluate_scale_calibration.py`)."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.evaluate_scale_calibration import (
    evaluate_linearity,
    evaluate_repeatability,
    load_linearity_csv,
    load_repeatability_csv,
    main as calib_main,
    plot_linearity_chart,
)
from scripts.plot_serial_weight import (
    apply_firmware_parity_filter,
    compute_noise_summary,
    generate_demo_weight_stream,
    load_samples_from_file,
    main as plotter_main,
    parse_serial_line,
    plot_raw_vs_filtered,
    save_samples_csv,
)


def test_parse_serial_line_json_csv_and_ignore_banners() -> None:
    assert parse_serial_line("") is None
    assert parse_serial_line("[NVS] Loaded calibrationFactor=420.5000") is None
    assert parse_serial_line("timestamp_ms,raw_grams,filtered_grams,std_grams,is_settled,sensor_online") is None

    json_sample = parse_serial_line(
        '{"shelf_id":"shelf_01","raw_grams":356.40,"filtered_grams":355.10,"std_grams":0.850,"is_settled":true,"sensor_online":true}',
        sample_idx=4,
    )
    assert json_sample is not None
    assert json_sample.raw_grams == pytest.approx(356.40)
    assert json_sample.filtered_grams == pytest.approx(355.10)
    assert json_sample.is_settled is True
    assert json_sample.sensor_online is True

    csv_sample = parse_serial_line("1500,712.50,710.20,1.250,1,1", sample_idx=10)
    assert csv_sample is not None
    assert csv_sample.timestamp_ms == pytest.approx(1500.0)
    assert csv_sample.filtered_grams == pytest.approx(710.20)
    assert csv_sample.is_settled is True


def test_firmware_parity_filter_rejects_impulse_spike_and_reduces_noise() -> None:
    # Constant 355g with two isolated EMI spikes (+120g, -90g) and jitter
    raw = [354.0, 356.5, 475.0, 355.2, 353.8, 355.0, 265.0, 354.7, 355.3, 355.1, 354.9, 355.0]
    samples = apply_firmware_parity_filter(raw)
    assert len(samples) == len(raw)

    # Filtered output must suppress single-sample 475g and 265g spikes cleanly
    assert max(s.filtered_grams for s in samples) < 360.0
    assert min(s.filtered_grams for s in samples) > 350.0
    assert samples[-1].is_settled is True

    summary = compute_noise_summary(samples)
    assert summary["filtered_jitter_std_g"] < summary["raw_jitter_std_g"]
    assert summary["noise_reduction_pct"] > 80.0


def test_demo_stream_save_reload_and_plot_cli(tmp_path: Path) -> None:
    csv_out = tmp_path / "demo_stream.csv"
    png_out = tmp_path / "demo_plot.png"

    rc = plotter_main(["--demo", "--output-csv", str(csv_out), "--output-png", str(png_out)])
    assert rc == 0
    assert csv_out.exists()
    assert png_out.exists() and png_out.stat().st_size > 5000

    reloaded = load_samples_from_file(csv_out)
    assert len(reloaded) == 120
    # Re-plot from offline file
    png_from_file = tmp_path / "from_file.png"
    plot_raw_vs_filtered(reloaded, png_from_file)
    assert png_from_file.exists()


def test_linearity_and_repeatability_evaluation_and_cli(tmp_path: Path) -> None:
    refs = [0.0, 200.0, 355.0, 710.0, 1065.0, 1500.0]
    meas_ok = [0.0, 199.0, 354.0, 712.0, 1063.0, 1505.0]
    lin_ok = evaluate_linearity(refs, meas_ok, full_scale_g=5000.0)
    assert lin_ok.passes_dod is True
    assert lin_ok.max_fs_error_pct < 0.2
    assert lin_ok.r_squared > 0.999

    meas_bad = [0.0, 200.0, 355.0, 710.0, 1065.0, 1580.0]  # 80g error on 5000g FS = 1.6%
    lin_bad = evaluate_linearity(refs, meas_bad, full_scale_g=5000.0)
    assert lin_bad.passes_dod is False
    assert lin_bad.max_fs_error_pct == pytest.approx(1.6)

    rep = evaluate_repeatability(355.0, [354.8, 355.2, 354.9, 355.1, 355.0])
    assert rep.trials == 5
    assert rep.mean_g == pytest.approx(355.0)
    assert rep.std_g < 0.2

    # Test CLI end-to-end with repo templates
    lin_csv = Path("data/calibration/linearity_template.csv")
    rep_csv = Path("data/calibration/repeatability_template.csv")
    chart_out = tmp_path / "linearity.png"
    rc = calib_main(
        [
            "--linearity-csv",
            str(lin_csv),
            "--repeatability-csv",
            str(rep_csv),
            "--output-png",
            str(chart_out),
        ]
    )
    assert rc == 0
    assert chart_out.exists() and chart_out.stat().st_size > 5000

    # Direct loader sanity check
    r_vals, m_vals = load_linearity_csv(lin_csv)
    assert len(r_vals) == len(m_vals) == 6
    ref_v, trial_vals = load_repeatability_csv(rep_csv)
    assert ref_v == pytest.approx(355.0)
    assert len(trial_vals) == 5
