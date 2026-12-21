"""Sprint 03-C3: Raw vs. Filtered HX711 Weight Signal Plotter & Logger.

Supports three operation modes:
1. Live Serial COM capture (`--port COM3 --baud 115200`), using lazy import of `pyserial`
   so offline plotting and automated testing work without serial hardware installed.
2. Offline log plotting (`--input path/to/stream.csv` or `.jsonl`), parsing both JSON
   and CSV lines emitted by `firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`.
3. Synthetic demo mode (`--demo`), simulating shelf load steps + Gaussian noise +
   transient hand-leaning spikes and running the exact C++-parity 5-sample median +
   5-sample moving average filter.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class WeightSample:
    """Single parsed weight sample from ESP32 Serial or log file."""

    sample_idx: int
    timestamp_ms: float
    raw_grams: float
    filtered_grams: float
    std_grams: float
    is_settled: bool
    sensor_online: bool


def _parse_bool(value: object, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "on"}:
            return True
        if low in {"false", "0", "no", "off"}:
            return False
    return default


def parse_serial_line(line: str, sample_idx: int = 0) -> WeightSample | None:
    """Parse one JSON or CSV line from ESP32 Serial output.

    Returns `None` for diagnostic log lines (`[WiFi]`, `[NVS]`, CSV headers, blanks).
    """
    text = line.strip()
    if not text or text.startswith("[") or text.startswith("==="):
        return None
    if text.lower().startswith("timestamp_ms,"):
        return None

    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            raw_g = float(obj["raw_grams"])
            filt_g = float(obj.get("filtered_grams", raw_g))
            std_g = float(obj.get("std_grams", 0.0))
            ts_ms = float(obj.get("timestamp_ms", sample_idx * 150.0))
            return WeightSample(
                sample_idx=sample_idx,
                timestamp_ms=ts_ms,
                raw_grams=raw_g,
                filtered_grams=filt_g,
                std_grams=std_g,
                is_settled=_parse_bool(obj.get("is_settled", True)),
                sensor_online=_parse_bool(obj.get("sensor_online", True)),
            )
        except (ValueError, KeyError, TypeError):
            return None

    parts = [p.strip() for p in text.split(",")]
    if len(parts) >= 3:
        try:
            ts_ms = float(parts[0])
            raw_g = float(parts[1])
            filt_g = float(parts[2])
            std_g = float(parts[3]) if len(parts) > 3 else 0.0
            settled = _parse_bool(parts[4], True) if len(parts) > 4 else True
            online = _parse_bool(parts[5], True) if len(parts) > 5 else True
            return WeightSample(
                sample_idx=sample_idx,
                timestamp_ms=ts_ms,
                raw_grams=raw_g,
                filtered_grams=filt_g,
                std_grams=std_g,
                is_settled=settled,
                sensor_online=online,
            )
        except ValueError:
            return None

    return None


def apply_firmware_parity_filter(
    raw_values: Sequence[float],
    median_win: int = 5,
    mean_win: int = 5,
    settle_std_threshold_g: float = 5.0,
    min_settled_samples: int = 3,
    sample_interval_ms: float = 150.0,
) -> list[WeightSample]:
    """Apply the exact 2-stage Median + Moving Average + Settling filter from ESP32 firmware."""
    if median_win < 1 or mean_win < 1:
        raise ValueError("Filter window sizes must be >= 1.")

    raw_ring: deque[float] = deque(maxlen=median_win)
    med_ring: deque[float] = deque(maxlen=mean_win)
    settled_streak = 0
    samples: list[WeightSample] = []

    for idx, raw_g in enumerate(raw_values):
        raw_ring.append(float(raw_g))
        sorted_raw = sorted(raw_ring)
        med_val = sorted_raw[len(sorted_raw) // 2]

        med_ring.append(med_val)
        filt_g = float(sum(med_ring) / len(med_ring))
        if len(med_ring) >= 2:
            mean = filt_g
            var = sum((x - mean) ** 2 for x in med_ring) / len(med_ring)
            std_g = float(math.sqrt(var))
        else:
            std_g = 0.0

        if len(med_ring) >= 2 and std_g <= settle_std_threshold_g:
            settled_streak += 1
        else:
            settled_streak = 0
        is_settled = settled_streak >= min_settled_samples

        samples.append(
            WeightSample(
                sample_idx=idx,
                timestamp_ms=idx * sample_interval_ms,
                raw_grams=float(raw_g),
                filtered_grams=filt_g,
                std_grams=std_g,
                is_settled=is_settled,
                sensor_online=True,
            )
        )
    return samples


def generate_demo_weight_stream(seed: int = 42) -> list[WeightSample]:
    """Generate a synthetic shelf load stream with step changes, ADC noise, and hand spikes."""
    rng = np.random.default_rng(seed)
    # 0g empty -> 355g (1 can) -> 710g (2 cans) -> hand lean spike -> 710g settled -> 355g
    true_profile = np.concatenate(
        [
            np.full(20, 0.0),
            np.full(25, 355.0),
            np.full(25, 710.0),
            np.full(3, 1450.0),  # transient shopper hand-leaning spike
            np.full(22, 710.0),
            np.full(25, 355.0),
        ]
    )
    adc_noise = rng.normal(0.0, 2.8, size=len(true_profile))
    # Inject two isolated 1-sample EMI glitches
    raw = true_profile + adc_noise
    raw[10] += 45.0
    raw[34] -= 38.0
    return apply_firmware_parity_filter(raw.tolist())


def compute_noise_summary(samples: Sequence[WeightSample]) -> dict[str, float]:
    """Compute steady-state noise reduction metrics comparing raw vs. filtered signals."""
    if len(samples) < 2:
        raise ValueError("Need at least 2 samples to compute noise summary.")

    raw_arr = np.array([s.raw_grams for s in samples], dtype=float)
    filt_arr = np.array([s.filtered_grams for s in samples], dtype=float)

    # First-difference std estimates high-frequency jitter independent of step changes
    raw_diff_std = float(np.std(np.diff(raw_arr)) / math.sqrt(2.0))
    filt_diff_std = float(np.std(np.diff(filt_arr)) / math.sqrt(2.0))

    reduction_pct = 0.0
    if raw_diff_std > 1e-9:
        reduction_pct = max(0.0, (1.0 - filt_diff_std / raw_diff_std) * 100.0)

    settled_ratio = sum(1 for s in samples if s.is_settled) / len(samples) * 100.0
    return {
        "sample_count": float(len(samples)),
        "raw_jitter_std_g": raw_diff_std,
        "filtered_jitter_std_g": filt_diff_std,
        "noise_reduction_pct": reduction_pct,
        "settled_ratio_pct": settled_ratio,
    }


def save_samples_csv(samples: Sequence[WeightSample], csv_path: Path) -> Path:
    """Persist captured weight samples as CSV for reproducibility & Sprint 03 reporting."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_idx", "timestamp_ms", "raw_grams", "filtered_grams", "std_grams", "is_settled", "sensor_online"]
        )
        for s in samples:
            writer.writerow(
                [
                    s.sample_idx,
                    f"{s.timestamp_ms:.1f}",
                    f"{s.raw_grams:.3f}",
                    f"{s.filtered_grams:.3f}",
                    f"{s.std_grams:.3f}",
                    int(s.is_settled),
                    int(s.sensor_online),
                ]
            )
    return csv_path


def load_samples_from_file(input_path: Path) -> list[WeightSample]:
    """Read captured CSV or JSONL serial log file into `WeightSample` list."""
    samples: list[WeightSample] = []
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        with input_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "raw_grams" in reader.fieldnames:
                for idx, row in enumerate(reader):
                    raw_g = float(row["raw_grams"])
                    filt_g = float(row.get("filtered_grams", raw_g))
                    std_g = float(row.get("std_grams", 0.0))
                    ts_ms = float(row.get("timestamp_ms", idx * 150.0))
                    samples.append(
                        WeightSample(
                            sample_idx=idx,
                            timestamp_ms=ts_ms,
                            raw_grams=raw_g,
                            filtered_grams=filt_g,
                            std_grams=std_g,
                            is_settled=_parse_bool(row.get("is_settled", True)),
                            sensor_online=_parse_bool(row.get("sensor_online", True)),
                        )
                    )
                return samples

    with input_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parsed = parse_serial_line(line, sample_idx=idx)
            if parsed is not None:
                samples.append(parsed)
    return samples


def plot_raw_vs_filtered(
    samples: Sequence[WeightSample],
    output_image: Path,
    title: str = "Sprint 03-C3: HX711 Raw vs. Filtered Weight Signal",
) -> Path:
    """Render a 2-panel Matplotlib figure comparing raw vs. filtered signals and std stability."""
    if not samples:
        raise ValueError("Cannot plot an empty sample sequence.")

    t_sec = np.array([s.timestamp_ms / 1000.0 for s in samples], dtype=float)
    raw_g = np.array([s.raw_grams for s in samples], dtype=float)
    filt_g = np.array([s.filtered_grams for s in samples], dtype=float)
    std_g = np.array([s.std_grams for s in samples], dtype=float)
    settled = np.array([s.is_settled for s in samples], dtype=bool)
    summary = compute_noise_summary(samples)

    output_image.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    ax1.plot(t_sec, raw_g, color="#94a3b8", linewidth=1.2, alpha=0.85, label="Raw HX711 (g)")
    ax1.plot(t_sec, filt_g, color="#1d4ed8", linewidth=2.2, label="Filtered (Median-5 + Mean-5)")
    if np.any(~settled):
        ax1.fill_between(
            t_sec,
            np.min(raw_g) - 20,
            np.max(raw_g) + 20,
            where=~settled,
            color="#fca5a5",
            alpha=0.25,
            label="Unsettled / Disturbed",
        )
    ax1.set_ylabel("Mass (grams)")
    ax1.set_title(
        f"{title}\nJitter σ: Raw={summary['raw_jitter_std_g']:.2f}g → Filtered={summary['filtered_jitter_std_g']:.2f}g "
        f"(Noise Reduction: {summary['noise_reduction_pct']:.1f}%)"
    )
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right")

    ax2.plot(t_sec, std_g, color="#0f766e", linewidth=1.6, label="Rolling Std (g)")
    ax2.axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Settle Threshold (5.0g)")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Std Dev (g)")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_image, dpi=180)
    plt.close(fig)
    return output_image


def capture_live_serial(
    port: str,
    baud: int = 115200,
    duration_s: float = 20.0,
    csv_mode_cmd: bool = True,
    boot_timeout_s: float = 15.0,
    raw_log_path: Path | None = None,
) -> list[WeightSample]:
    """Wait for ESP32 Wi-Fi boot timeout/connect, capture live Serial lines, and log raw stream."""
    try:
        import serial  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "pyserial is required for live COM capture. Install with: pip install pyserial"
        ) from exc

    samples: list[WeightSample] = []
    log_fh = None
    if raw_log_path is not None:
        raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = raw_log_path.open("a", encoding="utf-8")

    try:
        with serial.Serial(port, baud, timeout=1.0) as ser:
            if log_fh is not None:
                log_fh.write(f"\n=== plot_serial_weight live capture ({port} @ {baud}) ===\n")
            boot_deadline = time.monotonic() + boot_timeout_s
            while time.monotonic() < boot_deadline:
                boot_line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not boot_line:
                    continue
                if log_fh is not None:
                    log_fh.write(boot_line + "\n")
                if (
                    "[WiFi] Offline" in boot_line
                    or "[WiFi] Connected" in boot_line
                    or "[MQTT] Connected" in boot_line
                    or parse_serial_line(boot_line) is not None
                ):
                    break

            ser.write(b"s\n")
            status_deadline = time.monotonic() + 2.0
            while time.monotonic() < status_deadline:
                st_line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not st_line:
                    continue
                if log_fh is not None:
                    log_fh.write(st_line + "\n")
                print(st_line)
                if "[STATUS]" in st_line:
                    break

            if csv_mode_cmd:
                ser.write(b"csv\n")
            deadline = time.monotonic() + duration_s
            idx = 0
            while time.monotonic() < deadline:
                raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw_line:
                    continue
                if log_fh is not None:
                    log_fh.write(raw_line + "\n")
                parsed = parse_serial_line(raw_line, sample_idx=idx)
                if parsed is not None:
                    samples.append(parsed)
                    idx += 1
    finally:
        if log_fh is not None:
            log_fh.close()
    return samples


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sprint 03-C3: HX711 Raw vs Filtered Signal Plotter")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--port", type=str, help="Live COM port (e.g. COM3 or /dev/ttyUSB0)")
    group.add_argument("--input", type=Path, help="Offline CSV or JSONL log path")
    group.add_argument("--demo", action="store_true", help="Run synthetic shelf noise + spike demo")

    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    parser.add_argument("--duration", type=float, default=20.0, help="Capture duration in seconds (default: 20)")
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("output/sprint03/raw_vs_filtered.png"),
        help="Output plot PNG path",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("output/sprint03/weight_stream.csv"),
        help="Output CSV capture path",
    )
    parser.add_argument(
        "--raw-log",
        type=Path,
        help="Optional path to append raw ESP32 Serial log lines (including [STATUS]).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.demo:
        samples = generate_demo_weight_stream()
    elif args.input is not None:
        samples = load_samples_from_file(args.input)
    else:
        samples = capture_live_serial(
            port=args.port,
            baud=args.baud,
            duration_s=args.duration,
            raw_log_path=args.raw_log,
        )

    if not samples:
        raise SystemExit("No valid weight samples were collected.")

    csv_out = save_samples_csv(samples, args.output_csv)
    png_out = plot_raw_vs_filtered(samples, args.output_png)
    summary = compute_noise_summary(samples)

    print(f"Captured samples    : {int(summary['sample_count'])}")
    print(f"Raw jitter std      : {summary['raw_jitter_std_g']:.3f} g")
    print(f"Filtered jitter std : {summary['filtered_jitter_std_g']:.3f} g")
    print(f"Noise reduction     : {summary['noise_reduction_pct']:.1f} %")
    print(f"Settled ratio       : {summary['settled_ratio_pct']:.1f} %")
    print(f"Saved CSV log       : {csv_out}")
    print(f"Saved PNG chart     : {png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
