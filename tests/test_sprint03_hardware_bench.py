"""Unit tests for upgraded Sprint 03 hardware bench (`up`+`down`, `--status` raw serial log, and live plot capture)."""

from __future__ import annotations

import builtins
import csv
from pathlib import Path
import sys
import types

import pytest

from scripts.plot_serial_weight import capture_live_serial
from scripts.run_sprint03_hardware_bench import (
    build_linearity_schedule,
    run_linearity_session,
)


class _FakeSerial:
    """In-memory mock mimicking `serial.Serial` for offline deterministic tests."""

    def __init__(self, script_lines: list[bytes]) -> None:
        self._rx = list(script_lines)
        self.tx: list[bytes] = []

    def __enter__(self) -> _FakeSerial:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def reset_input_buffer(self) -> None:
        return None

    def write(self, data: bytes) -> int:
        self.tx.append(data)
        return len(data)

    def readline(self) -> bytes:
        if self._rx:
            return self._rx.pop(0)
        return b""


def test_build_linearity_schedule_up_and_down() -> None:
    sched_both = build_linearity_schedule([0, 346, 692, 1038], include_down=True)
    assert sched_both == [
        (0, 0.0, "up"),
        (1, 346.0, "up"),
        (2, 692.0, "up"),
        (3, 1038.0, "up"),
        (4, 692.0, "down"),
        (5, 346.0, "down"),
        (6, 0.0, "down"),
    ]
    sched_up = build_linearity_schedule([0, 346, 692], include_down=False)
    assert sched_up == [(0, 0.0, "up"), (1, 346.0, "up"), (2, 692.0, "up")]


def test_run_linearity_session_records_up_down_and_raw_status_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rx_lines: list[bytes] = [
        b"[STATUS] calibrationFactor=-412.3500, tareOffset=445000, mode=JSON\n",
    ]
    # 3 levels (0, 346, 692) up + down => 5 steps * (4 warmup + 5 settled = 9 lines each)
    for val in (0.1, 346.2, 691.8, 346.5, 0.2):
        for i in range(9):
            line = f"{1000 + i * 150},{val:.2f},{val:.2f},0.200,1,1\n".encode("utf-8")
            rx_lines.append(line)

    fake_ser = _FakeSerial(rx_lines)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    out_csv = tmp_path / "linearity_real.csv"
    raw_log = tmp_path / "serial_session_real.log"

    run_linearity_session(
        port="COM9",
        baud=115200,
        output_csv=out_csv,
        levels=[0.0, 346.0, 692.0],
        include_down=True,
        raw_log_path=raw_log,
        ser_conn=fake_ser,
    )

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["direction"] for r in rows] == ["up", "up", "up", "down", "down"]
    assert [float(r["reference_g"]) for r in rows] == [0.0, 346.0, 692.0, 346.0, 0.0]
    assert b"s\n" in fake_ser.tx

    log_text = raw_log.read_text(encoding="utf-8")
    assert "[STATUS] calibrationFactor=-412.3500, tareOffset=445000" in log_text
    assert "[LINEARITY SUMMARY]" in log_text


def test_capture_live_serial_waits_for_wifi_boot_and_logs_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rx_lines: list[bytes] = [
        b"[NVS] Loaded calibrationFactor=-412.3500, tareOffset=445000\n",
        b"........\n",
        b"[WiFi] Offline mode (Serial JSON/CSV output stays active).\n",
        b"[STATUS] calibrationFactor=-412.3500, tareOffset=445000, mode=JSON\n",
        b"timestamp_ms,raw_grams,filtered_grams,std_grams,is_settled,sensor_online\n",
        b"1000,347.10,346.15,0.400,1,1\n",
        b"1150,345.80,346.05,0.350,1,1\n",
    ]
    fake_ser = _FakeSerial(rx_lines)
    fake_serial_mod = types.SimpleNamespace(Serial=lambda *_args, **_kwargs: fake_ser)
    monkeypatch.setitem(sys.modules, "serial", fake_serial_mod)

    raw_log = tmp_path / "plot_serial.log"
    samples = capture_live_serial(
        port="COM9",
        baud=115200,
        duration_s=0.15,
        raw_log_path=raw_log,
    )

    assert len(samples) == 2
    assert samples[0].filtered_grams == pytest.approx(346.15)
    assert fake_ser.tx[:2] == [b"s\n", b"csv\n"]
    log_text = raw_log.read_text(encoding="utf-8")
    assert "[STATUS] calibrationFactor=-412.3500" in log_text
