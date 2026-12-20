"""Interactive Hardware Calibration & Bench Verification CLI for Sprint 03 (S03-H1/H2/H3).

Helps automate the real ESP32 + HX711 bench workflow over USB Serial:
  1. Auto-detect ESP32 USB-UART COM ports (`--list-ports`, skipping Bluetooth ports).
  2. Send NVS calibration commands (`--tare`, `--cal 355.0`).
  3. Interactively record Linearity levels (`--mode linearity`) into
     `data/calibration/linearity_real.csv`.
  4. Interactively record 30 Repeatability trials (`--mode repeatability`) into
     `data/calibration/repeatability_real.csv`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.evaluate_scale_calibration import evaluate_linearity, evaluate_repeatability, plot_linearity_chart
from scripts.plot_serial_weight import WeightSample, parse_serial_line


def list_candidate_ports() -> list[tuple[str, str]]:
    """Return available serial ports sorted with USB-UART bridges first."""
    try:
        from serial.tools import list_ports  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("pyserial is required. Install via `pip install pyserial`.") from exc

    usb_ports: list[tuple[str, str]] = []
    other_ports: list[tuple[str, str]] = []
    for p in list_ports.comports():
        desc = f"{p.description or ''} ({p.manufacturer or ''})".strip()
        low = desc.lower()
        if any(k in low for k in ("cp210", "ch340", "ch910", "ftdi", "usb", "uart", "silicon")):
            usb_ports.append((p.device, desc))
        elif "bluetooth" not in low:
            other_ports.append((p.device, desc))
    return usb_ports + other_ports


def detect_esp32_port(explicit_port: str | None = None) -> str:
    """Resolve user-supplied port or auto-select the first USB-UART ESP32 port."""
    if explicit_port:
        return explicit_port
    candidates = list_candidate_ports()
    if not candidates:
        raise RuntimeError(
            "Khong tim thay cong COM USB cua ESP32! Hay cam cap USB truyen du lieu vao ESP32 "
            "va kiem tra driver CP210x / CH340."
        )
    return candidates[0][0]


def wait_for_esp32_ready(ser: object, timeout_s: float = 15.0) -> None:
    """Wait until ESP32 finishes 8s Wi-Fi boot attempt and enters `loop()`."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw_bytes = ser.readline()  # type: ignore[attr-defined]
        if not raw_bytes:
            continue
        line = raw_bytes.decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        print(line)
        if (
            "[WiFi] Offline" in line
            or "[WiFi] Connected" in line
            or "[MQTT] Connected" in line
            or parse_serial_line(line) is not None
        ):
            return
    raise TimeoutError(f"ESP32 chua vao duoc loop() sau {timeout_s}s.")


def read_settled_window(
    ser: object,
    num_samples: int = 5,
    timeout_s: float = 12.0,
) -> float:
    """Switch ESP32 stream to CSV if needed and average `num_samples` settled readings."""
    # Flush old buffered lines, request CSV continuous stream
    ser.reset_input_buffer()  # type: ignore[attr-defined]
    ser.write(b"csv\n")       # type: ignore[attr-defined]

    deadline = time.monotonic() + timeout_s
    collected: list[float] = []
    last_raw_seen: float | None = None
    idx = 0
    warmup_seen = 0

    while time.monotonic() < deadline:
        raw_bytes = ser.readline()  # type: ignore[attr-defined]
        if not raw_bytes:
            continue
        line = raw_bytes.decode("utf-8", errors="ignore").strip()
        sample: WeightSample | None = parse_serial_line(line, sample_idx=idx)
        idx += 1
        if sample is None or not sample.sensor_online:
            continue
        last_raw_seen = sample.filtered_grams
        if warmup_seen < 4:
            warmup_seen += 1
            continue
        if sample.is_settled:
            collected.append(sample.filtered_grams)
            if len(collected) >= num_samples:
                return round(float(np.mean(collected)), 2)
        else:
            collected.clear()

    if last_raw_seen is not None and not collected:
        raise TimeoutError(
            f"Tin hieu chua on dinh (`is_settled=1`) trong {timeout_s}s "
            f"(gia tri gan nhat: {last_raw_seen:.2f} g)."
        )
    raise TimeoutError(f"Khong nhan duoc du lieu tu ESP32 trong {timeout_s}s.")


def run_linearity_session(
    port: str,
    baud: int,
    output_csv: Path,
    levels: Sequence[float],
    ser_conn: object | None = None,
) -> Path:
    """Interactive guide to capture 5-6 reference levels into linearity CSV."""
    import serial  # type: ignore[import-untyped]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    def _run(ser: object) -> None:
        print(f"\n=== BAT DAU DO LINEARITY (S03-H2) — {len(levels)} MUC ===")
        print("Meo: Co the nhap chinh xac khoi luong qua can (vi du: 330) roi Enter, hoac chi bam Enter de dung muc goi y.")
        for level_id, ref_g in enumerate(levels):
            raw_in = input(
                f"\n-> Muc {level_id} (goi y ~{ref_g:.1f}g): Dat vat len tam khay, doi 2-3s, nhap gram thuc te (hoac Enter = {ref_g:.1f}g): "
            ).strip()
            actual_ref = float(raw_in) if raw_in else float(ref_g)
            print("   Dang doc 5 mau on dinh tu ESP32...")
            measured_g = read_settled_window(ser, num_samples=5, timeout_s=15.0)
            err_g = measured_g - actual_ref
            print(f"   Ket qua: Tham chieu = {actual_ref:.2f}g | Do duoc = {measured_g:.2f}g | Sai so = {err_g:+.2f}g")
            rows.append(
                {
                    "level_id": level_id,
                    "reference_g": round(actual_ref, 2),
                    "measured_g": measured_g,
                    "direction": "up",
                    "notes": "real_hardware_sprint03",
                }
            )

    if ser_conn is not None:
        _run(ser_conn)
    else:
        with serial.Serial(port=port, baudrate=baud, timeout=1.0) as ser:
            print(f"\n[LINEARITY] Da ket noi {port} @ {baud} baud. Dang cho ESP32 khoi dong (~8s)...")
            wait_for_esp32_ready(ser, timeout_s=15.0)
            _run(ser)

    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["level_id", "reference_g", "measured_g", "direction", "notes"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[SAVED] Da luu bang Linearity thuc te tai: {output_csv}")

    lin_metrics = evaluate_linearity([float(r["reference_g"]) for r in rows], [float(r["measured_g"]) for r in rows])
    print(
        f"[LINEARITY SUMMARY] Max Error = {lin_metrics.max_abs_error_g:.2f}g "
        f"({lin_metrics.max_fs_error_pct:.3f}% FS) | R^2 = {lin_metrics.r_squared:.6f} | "
        f"DoD <=1% FS: {'PASS' if lin_metrics.passes_dod else 'FAIL'}"
    )
    return output_csv


def run_repeatability_session(
    port: str,
    baud: int,
    output_csv: Path,
    reference_g: float = 355.0,
    trials: int = 30,
    ser_conn: object | None = None,
) -> Path:
    """Interactive guide to record 30 load/unload repeatability trials."""
    import serial  # type: ignore[import-untyped]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    def _run(ser: object) -> None:
        print(f"\n=== BAT DAU DO REPEATABILITY (S03-H3) — {trials} LAN ===")
        print(f"Vat chuan co dinh: {reference_g:.1f}g. Moi lan dat xuong khay -> doi 2-3s -> bam [Enter] -> nhac ra.")
        for t in range(1, trials + 1):
            pos_in = input(
                f"\n-> Lan {t}/{trials}: Dat vat {reference_g:.1f}g len khay, doi 2-3s roi bam [Enter] (hoac nhap vi tri vd 'center'): "
            ).strip()
            measured_g = read_settled_window(ser, num_samples=5, timeout_s=15.0)
            print(f"   Ghi nhan lan {t}: {measured_g:.2f} g (sai so {measured_g - reference_g:+.2f} g)")
            rows.append(
                {
                    "trial": t,
                    "reference_g": round(reference_g, 2),
                    "measured_g": measured_g,
                    "position_note": pos_in or "real_trial",
                }
            )
            if t < trials:
                print("   -> Nhac vat ra khoi khay, doi ve ~0g truoc khi dat lan tiep theo.")

    if ser_conn is not None:
        _run(ser_conn)
    else:
        with serial.Serial(port=port, baudrate=baud, timeout=1.0) as ser:
            print(f"\n[REPEATABILITY] Da ket noi {port} @ {baud} baud. Dang cho ESP32 khoi dong (~8s)...")
            wait_for_esp32_ready(ser, timeout_s=15.0)
            _run(ser)

    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["trial", "reference_g", "measured_g", "position_note"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[SAVED] Da luu bang Repeatability {trials} lan tai: {output_csv}")

    if len(rows) >= 2:
        rep_metrics = evaluate_repeatability(reference_g, [float(r["measured_g"]) for r in rows])
        print(
            f"[REPEATABILITY SUMMARY] Mean = {rep_metrics.mean_g:.2f}g | "
            f"Std = {rep_metrics.std_g:.3f}g | Bias = {rep_metrics.bias_g:+.2f}g | CV = {rep_metrics.cv_pct:.3f}%"
        )
    return output_csv


def run_full_bench_session(
    port: str,
    baud: int,
    linearity_csv: Path,
    repeatability_csv: Path,
    output_png: Path,
    levels: Sequence[float],
    reference_g: float = 355.0,
    trials: int = 30,
) -> None:
    """Run S03-H2 (Linearity) + S03-H3 (30-trial Repeatability) + DoD plot in one USB session."""
    import serial  # type: ignore[import-untyped]

    with serial.Serial(port=port, baudrate=baud, timeout=1.0) as ser:
        print(f"\n[FULL BENCH] Da ket noi {port} @ {baud} baud. Dang cho ESP32 khoi dong (~8s)...")
        wait_for_esp32_ready(ser, timeout_s=15.0)
        run_linearity_session(port, baud, linearity_csv, levels=levels, ser_conn=ser)
        input("\n>>> Da xong phan Linearity! Hay don trong khay can va bam [Enter] de chuyen sang 30 lan Repeatability...")
        run_repeatability_session(port, baud, repeatability_csv, reference_g=reference_g, trials=trials, ser_conn=ser)

    from scripts.evaluate_scale_calibration import load_linearity_csv

    refs, meas = load_linearity_csv(linearity_csv)
    lin_m = evaluate_linearity(refs, meas, full_scale_g=5000.0)
    plot_linearity_chart(refs, meas, lin_m, output_png)
    print(f"\n[DONE] Da xuat do thi kiem dinh Sprint 03 tai: {output_png}")


def send_calibration_command(port: str, baud: int, command: str) -> None:
    """Wait for ESP32 boot, send tare/calibrate/status command, and show live verification."""
    import serial  # type: ignore[import-untyped]

    with serial.Serial(port=port, baudrate=baud, timeout=1.0) as ser:
        print(f"[SERIAL] Dang ket noi {port} @ {baud} baud (cho ESP32 qua buoc WiFi ~8s)...")
        wait_for_esp32_ready(ser, timeout_s=15.0)
        # Ensure loop() has sampled at least once so `currentRawGrams` is populated
        sample_deadline = time.monotonic() + 2.5
        while time.monotonic() < sample_deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line and parse_serial_line(line) is not None:
                break

        ser.write((command.strip() + "\n").encode("utf-8"))
        ack_seen = False
        ack_deadline = time.monotonic() + 8.0
        while time.monotonic() < ack_deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            print(line)
            if (
                "[CALIB]" in line
                or "[STATUS]" in line
                or "[NVS] Calibration cleared" in line
            ):
                ack_seen = True
                break
            if "[NVS]" in line:
                ack_seen = True
        if not ack_seen:
            print("[WARN] Khong nhan duoc phan hoi [CALIB] tu ESP32.")

        # Wait ~2.3s (15 samples @ 150ms) so 2-stage filter (Median 5 + Mean 5) & 2s settle timer clear old state
        ser.write(b"csv\n")
        flush_count = 0
        shown = 0
        ver_deadline = time.monotonic() + 10.0
        while shown < 3 and time.monotonic() < ver_deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            sample = parse_serial_line(line)
            if sample is not None:
                if flush_count < 15:
                    flush_count += 1
                    continue
                print(
                    f"[VERIFY] filtered={sample.filtered_grams:.2f}g | raw={sample.raw_grams:.2f}g "
                    f"| settled={sample.is_settled} | online={sample.sensor_online}"
                )
                shown += 1
        ser.write(b"json\n")


def monitor_serial_stream(port: str, baud: int, max_samples: int = 10) -> None:
    """Print live parsed readings from ESP32 after boot."""
    import serial  # type: ignore[import-untyped]

    with serial.Serial(port=port, baudrate=baud, timeout=1.0) as ser:
        print(f"[MONITOR] Dang ket noi {port} @ {baud} baud...")
        wait_for_esp32_ready(ser, timeout_s=15.0)
        ser.write(b"csv\n")
        count = 0
        deadline = time.monotonic() + max(10.0, max_samples * 1.5)
        while count < max_samples and time.monotonic() < deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            sample = parse_serial_line(line)
            if sample is not None:
                count += 1
                print(f"[{count}] filtered={sample.filtered_grams:.2f}g | raw={sample.raw_grams:.2f}g | settled={sample.is_settled} | online={sample.sensor_online}")
            else:
                print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sprint 03 Real Hardware Bench CLI.")
    parser.add_argument("--list-ports", action="store_true", help="List detected USB Serial COM ports.")
    parser.add_argument("--port", type=str, help="Explicit COM port (e.g., COM3). Auto-detected if omitted.")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baudrate (default 115200).")
    parser.add_argument("--tare", action="store_true", help="Send 't' command to zero and save NVS tareOffset.")
    parser.add_argument("--cal", type=float, help="Send 'c <grams>' command to calibrate against known mass.")
    parser.add_argument("--reset-nvs", action="store_true", help="Send 'r' command to reset NVS calibrationFactor to default (420.5).")
    parser.add_argument("--status", action="store_true", help="Print ESP32 NVS calibration status ('s').")
    parser.add_argument("--monitor", type=int, metavar="N", help="Stream N live samples from ESP32.")
    parser.add_argument("--mode", choices=["linearity", "repeatability", "full"], help="Run interactive real-data capture.")
    parser.add_argument("--levels", type=str, default="0,200,355,710,1065,1500", help="Comma-separated reference levels (g).")
    parser.add_argument("--ref-g", type=float, default=355.0, help="Reference mass for repeatability trials.")
    parser.add_argument("--trials", type=int, default=30, help="Number of repeatability trials (default 30).")
    parser.add_argument("--output-csv", type=Path, help="Destination CSV path.")
    parser.add_argument("--output-png", type=Path, default=Path("output/sprint03/linearity_curve_real.png"), help="Destination PNG plot for --mode full.")
    args = parser.parse_args(argv)

    if args.list_ports:
        ports = list_candidate_ports()
        if not ports:
            print("No USB Serial ports detected.")
            return 1
        for dev, desc in ports:
            print(f"{dev}: {desc}")
        return 0

    port = detect_esp32_port(args.port)
    if args.tare:
        send_calibration_command(port, args.baud, "t")
        return 0
    if args.cal is not None:
        send_calibration_command(port, args.baud, f"c {args.cal}")
        return 0
    if args.reset_nvs:
        send_calibration_command(port, args.baud, "r")
        return 0
    if args.status:
        send_calibration_command(port, args.baud, "s")
        return 0
    if args.monitor is not None:
        monitor_serial_stream(port, args.baud, max_samples=max(1, args.monitor))
        return 0

    levels = [float(x.strip()) for x in args.levels.split(",") if x.strip()]
    if args.mode == "linearity":
        out = args.output_csv or Path("data/calibration/linearity_real.csv")
        run_linearity_session(port, args.baud, out, levels=levels)
        return 0
    if args.mode == "repeatability":
        out = args.output_csv or Path("data/calibration/repeatability_real.csv")
        run_repeatability_session(port, args.baud, out, reference_g=args.ref_g, trials=args.trials)
        return 0
    if args.mode == "full":
        run_full_bench_session(
            port=port,
            baud=args.baud,
            linearity_csv=Path("data/calibration/linearity_real.csv"),
            repeatability_csv=Path("data/calibration/repeatability_real.csv"),
            output_png=args.output_png,
            levels=levels,
            reference_g=args.ref_g,
            trials=args.trials,
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
