"""Unit tests for R3 Agent Dashboard — ESP32 MQTT Bridge, Digital Twin State & Streamlit Smoke (`dashboard/`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.mqtt_ingest import (
    LiveMqttWeightSource,
    MqttConfig,
    ReplayWeightSource,
    parse_esp32_mqtt_message,
)
from dashboard.twin_state import DigitalTwinController


def test_parse_esp32_firmware_json_and_live_mqtt_queue() -> None:
    # Exact format emitted by firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino
    ino_payload = (
        '{"shelf_id":"shelf_01","raw_grams":1401.25,"filtered_grams":1400.10,'
        '"std_grams":1.120,"is_settled":true,"sensor_online":true}'
    )
    env = parse_esp32_mqtt_message("smart_shelf/shelf_01/weight", ino_payload)
    assert env.reading.shelf_id == "shelf_01"
    assert env.reading.filtered_grams == pytest.approx(1400.10)
    assert env.reading.is_settled is True
    assert env.reading.sensor_online is True

    # Test LiveMqttWeightSource with an injectable mock paho client
    subscribed: list[str] = []

    class _MockMqttClient:
        def __init__(self) -> None:
            self.on_connect = None
            self.on_disconnect = None
            self.on_message = None

        def connect(self, host: str, port: int, keepalive: int) -> None:
            if self.on_connect:
                self.on_connect(self, None, None, 0)

        def subscribe(self, topic: str) -> None:
            subscribed.append(topic)

        def loop_start(self) -> None:
            pass

        def loop_stop(self) -> None:
            pass

        def disconnect(self) -> None:
            if self.on_disconnect:
                self.on_disconnect(self, None, 0)

    source = LiveMqttWeightSource(
        config=MqttConfig(topic="smart_shelf/+/weight"),
        client_factory=_MockMqttClient,
    )
    assert source.connect() is True
    assert source.is_connected is True
    assert subscribed == ["smart_shelf/+/weight"]

    # Simulate incoming valid + malformed messages via callback
    source._on_message(
        None,
        None,
        SimpleNamespace(topic="smart_shelf/shelf_01/weight", payload=ino_payload.encode("utf-8")),
    )
    source._on_message(
        None,
        None,
        SimpleNamespace(topic="smart_shelf/shelf_01/weight", payload=b"{bad json"),
    )

    drained = source.drain()
    assert len(drained) == 1
    assert drained[0].reading.filtered_grams == pytest.approx(1400.10)
    assert source.malformed_count == 1
    source.disconnect()
    assert source.is_connected is False


def test_digital_twin_controller_scenarios_and_red_alerts(tmp_path: Path) -> None:
    ctrl = DigitalTwinController(
        shelf_id="shelf_01",
        num_slots=3,
        unit_weight_g=350.0,
        jsonl_path=tmp_path / "digital_twin_decisions.jsonl",
    )

    snap_ok = ctrl.step_scenario("normal_agreement")
    assert snap_ok.has_red_alert is False
    assert snap_ok.alert_level == "NONE"
    assert snap_ok.fusion_snapshot.total_final_count == 4

    snap_red = ctrl.step_scenario("slot_conflict")
    assert snap_red.has_red_alert is True
    assert snap_red.alert_level == "RED"
    assert any(s.is_conflict and s.border_color_hex == "#e74c3c" for s in snap_red.slots)

    slot_df = ctrl.to_slot_dataframe()
    timeline_df = ctrl.to_timeline_dataframe()
    assert len(slot_df) == 3
    assert len(timeline_df) == 2


def test_streamlit_digital_twin_app_smoke() -> None:
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "digital_twin_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    # Default boot includes a red conflict scenario -> st.error banner must be rendered
    assert len(at.error) >= 1
