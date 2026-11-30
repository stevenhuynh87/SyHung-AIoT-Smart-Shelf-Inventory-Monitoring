"""ESP32 HX711 MQTT Payload Ingestion and Hardware-Free Replay Source (Milestone M3).

Provides:
- `MqttConfig` and `MqttPayloadEnvelope`
- `parse_esp32_mqtt_message`: Parses exact JSON payloads emitted by
  `firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino` (`smart_shelf/+/weight`) as well
  as multi-slot weight payloads.
- `LiveMqttWeightSource`: Thread-safe `paho-mqtt` (`CallbackAPIVersion.VERSION2`)
  subscriber backed by `queue.Queue`.
- `ReplayWeightSource`: Deterministic offline replay/simulation source producing
  firmware-compatible MQTT envelopes when no physical ESP32 or broker is connected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import queue
import threading
from typing import Any, Callable, Mapping, Sequence

from fusion.schemas import WeightReading, utc_now_iso


def _ensure_finite_float(value: Any, field_name: str, default: float | None = None) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        if default is not None:
            return float(default)
        raise ValueError(f"Invalid numeric value for '{field_name}': {value!r}") from exc
    if not math.isfinite(num):
        if default is not None:
            return float(default)
        raise ValueError(f"Non-finite numeric value for '{field_name}': {value!r}")
    return num


def _parse_bool_flag(value: Any, default: bool = True) -> bool:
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


@dataclass(frozen=True)
class MqttConfig:
    """Configuration for connecting to the ESP32 Smart Shelf MQTT Broker."""

    broker_host: str = "192.168.1.100"
    broker_port: int = 1883
    shelf_id: str = "shelf_01"
    topic: str = "smart_shelf/+/weight"
    client_id: str = "SmartShelf_Dashboard"
    keepalive: int = 60
    stale_timeout_s: float = 12.0
    max_queue_size: int = 256


@dataclass(frozen=True)
class MqttPayloadEnvelope:
    """Parsed MQTT weight message from ESP32 firmware or replay generator."""

    topic: str
    reading: WeightReading
    raw_payload: dict[str, Any]
    received_at: str = field(default_factory=utc_now_iso)
    slot_id: str | None = None
    slot_readings: dict[str, WeightReading] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "reading": self.reading.to_dict(),
            "raw_payload": dict(self.raw_payload),
            "received_at": self.received_at,
            "slot_id": self.slot_id,
            "slot_readings": {k: v.to_dict() for k, v in self.slot_readings.items()},
        }


def _extract_topic_ids(topic: str, default_shelf_id: str = "shelf_01") -> tuple[str, str | None]:
    """Extract `(shelf_id, slot_id)` from topics like `smart_shelf/shelf_01/weight`
    or `smart_shelf/shelf_01/slots/slot_1/weight`.
    """
    parts = [p.strip() for p in str(topic or "").split("/") if p.strip()]
    shelf_id = default_shelf_id
    slot_id: str | None = None

    if len(parts) >= 2 and parts[0] == "smart_shelf" and parts[1] != "+":
        shelf_id = parts[1]
    if "slots" in parts:
        idx = parts.index("slots")
        if idx + 1 < len(parts):
            slot_id = parts[idx + 1]
    elif "slot" in parts:
        idx = parts.index("slot")
        if idx + 1 < len(parts):
            slot_id = parts[idx + 1]
    return shelf_id, slot_id


def parse_esp32_mqtt_message(
    topic: str,
    payload: str | bytes | bytearray | Mapping[str, Any],
    default_shelf_id: str = "shelf_01",
) -> MqttPayloadEnvelope:
    """Parse an ESP32 HX711 MQTT JSON payload into a validated `MqttPayloadEnvelope`.

    Matches the exact `snprintf` format from `firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`:
    `{"shelf_id":"shelf_01","raw_grams":1050.20,"filtered_grams":1050.00,"std_grams":1.100,"is_settled":true,"sensor_online":true}`
    while also supporting optional `slot_id` and per-slot `slot_weights` / `slots` maps.
    """
    if isinstance(payload, (bytes, bytearray)):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("MQTT payload bytes are not valid UTF-8.") from exc
        data = json.loads(text)
    elif isinstance(payload, str):
        if not payload.strip():
            raise ValueError("MQTT payload string cannot be empty.")
        data = json.loads(payload)
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise TypeError(f"Unsupported MQTT payload type: {type(payload).__name__}")

    if not isinstance(data, dict):
        raise ValueError("Decoded MQTT JSON payload must be a JSON object/dict.")

    topic_shelf_id, topic_slot_id = _extract_topic_ids(topic, default_shelf_id=default_shelf_id)
    shelf_id = str(data.get("shelf_id") or topic_shelf_id or default_shelf_id).strip() or default_shelf_id
    slot_id_raw = data.get("slot_id", topic_slot_id)
    slot_id = str(slot_id_raw).strip() if slot_id_raw is not None and str(slot_id_raw).strip() else None

    if "raw_grams" not in data and "filtered_grams" not in data and "slot_weights" not in data:
        raise ValueError("MQTT payload must contain 'raw_grams', 'filtered_grams', or 'slot_weights'.")

    slot_readings: dict[str, WeightReading] = {}
    raw_slots = data.get("slot_weights") or data.get("slots")
    if isinstance(raw_slots, Mapping):
        for s_id, s_val in raw_slots.items():
            s_key = str(s_id).strip()
            if not s_key:
                continue
            if isinstance(s_val, Mapping):
                s_raw = _ensure_finite_float(
                    s_val.get("raw_grams", s_val.get("filtered_grams", 0.0)),
                    f"slot_weights[{s_key}].raw_grams",
                )
                s_filt = _ensure_finite_float(
                    s_val.get("filtered_grams", s_raw),
                    f"slot_weights[{s_key}].filtered_grams",
                )
                s_std = max(0.0, _ensure_finite_float(s_val.get("std_grams", 0.0), "std_grams", default=0.0))
                s_settled = _parse_bool_flag(s_val.get("is_settled", data.get("is_settled", True)), True)
                s_online = _parse_bool_flag(
                    s_val.get("sensor_online", data.get("sensor_online", True)), True
                )
            else:
                s_raw = _ensure_finite_float(s_val, f"slot_weights[{s_key}]")
                s_filt = s_raw
                s_std = max(0.0, _ensure_finite_float(data.get("std_grams", 0.0), "std_grams", default=0.0))
                s_settled = _parse_bool_flag(data.get("is_settled", True), True)
                s_online = _parse_bool_flag(data.get("sensor_online", True), True)

            slot_readings[s_key] = WeightReading(
                shelf_id=shelf_id,
                raw_grams=round(s_raw, 2),
                filtered_grams=round(s_filt, 2),
                std_grams=round(s_std, 3),
                is_settled=s_settled,
                sensor_online=s_online,
                timestamp=str(data.get("timestamp", utc_now_iso())),
            )

    if "raw_grams" in data or "filtered_grams" in data:
        raw_g = _ensure_finite_float(
            data.get("raw_grams", data.get("filtered_grams", 0.0)),
            "raw_grams",
        )
        filt_g = _ensure_finite_float(
            data.get("filtered_grams", raw_g),
            "filtered_grams",
        )
    elif slot_readings:
        raw_g = sum(r.raw_grams for r in slot_readings.values())
        filt_g = sum(r.filtered_grams for r in slot_readings.values())
    else:
        raw_g = 0.0
        filt_g = 0.0

    std_g = max(0.0, _ensure_finite_float(data.get("std_grams", 0.0), "std_grams", default=0.0))
    is_settled = _parse_bool_flag(data.get("is_settled", True), True)
    sensor_online = _parse_bool_flag(data.get("sensor_online", True), True)
    ts = str(data.get("timestamp", utc_now_iso()))

    reading = WeightReading(
        shelf_id=shelf_id,
        raw_grams=round(raw_g, 2),
        filtered_grams=round(filt_g, 2),
        std_grams=round(std_g, 3),
        is_settled=is_settled,
        sensor_online=sensor_online,
        timestamp=ts,
    )
    if slot_id is not None and slot_id not in slot_readings:
        slot_readings[slot_id] = reading

    return MqttPayloadEnvelope(
        topic=str(topic or f"smart_shelf/{shelf_id}/weight"),
        reading=reading,
        raw_payload=dict(data),
        received_at=utc_now_iso(),
        slot_id=slot_id,
        slot_readings=slot_readings,
    )


class LiveMqttWeightSource:
    """Thread-safe MQTT subscriber for ESP32 HX711 weight telemetry."""

    def __init__(
        self,
        config: MqttConfig | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config or MqttConfig()
        self._client_factory = client_factory
        self._queue: queue.Queue[MqttPayloadEnvelope] = queue.Queue(
            maxsize=max(1, int(self.config.max_queue_size))
        )
        self._latest: MqttPayloadEnvelope | None = None
        self._connected: bool = False
        self._last_error: str | None = None
        self._malformed_count: int = 0
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def malformed_count(self) -> int:
        with self._lock:
            return self._malformed_count

    def _create_default_client(self) -> Any:
        import paho.mqtt.client as mqtt

        if hasattr(mqtt, "CallbackAPIVersion"):
            return mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.config.client_id,
            )
        return mqtt.Client(client_id=self.config.client_id)

    def _on_connect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, *args: Any) -> None:
        rc_val = getattr(reason_code, "value", reason_code)
        ok = rc_val == 0 or str(reason_code).lower() in {"0", "success", "normal"}
        with self._lock:
            self._connected = bool(ok)
            if not ok:
                self._last_error = f"MQTT connect rejected with code: {reason_code}"
        if ok and client is not None:
            client.subscribe(self.config.topic)

    def _on_disconnect(self, client: Any, userdata: Any, *args: Any) -> None:
        with self._lock:
            self._connected = False

    def _on_message(self, client: Any, userdata: Any, msg: Any) -> None:
        topic = getattr(msg, "topic", self.config.topic)
        payload = getattr(msg, "payload", b"")
        try:
            self.inject_message(topic=topic, payload=payload)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            with self._lock:
                self._malformed_count += 1
                self._last_error = f"Malformed MQTT payload on {topic}: {exc}"

    def inject_message(
        self,
        topic: str,
        payload: str | bytes | bytearray | Mapping[str, Any],
    ) -> MqttPayloadEnvelope:
        """Parse and enqueue an incoming MQTT message (thread-safe)."""
        envelope = parse_esp32_mqtt_message(
            topic=topic,
            payload=payload,
            default_shelf_id=self.config.shelf_id,
        )
        with self._lock:
            self._latest = envelope
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put_nowait(envelope)
        return envelope

    def connect(self) -> bool:
        """Connect to the configured MQTT broker and start background network loop."""
        try:
            client = (
                self._client_factory()
                if self._client_factory is not None
                else self._create_default_client()
            )
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            client.connect(
                self.config.broker_host,
                int(self.config.broker_port),
                int(self.config.keepalive),
            )
            if hasattr(client, "loop_start"):
                client.loop_start()
            with self._lock:
                self._client = client
                self._connected = True
                self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._connected = False
                self._last_error = f"MQTT connection failed: {exc}"
            return False

    def disconnect(self) -> None:
        """Stop background loop and disconnect from broker."""
        with self._lock:
            client = self._client
            self._client = None
            self._connected = False
        if client is not None:
            try:
                if hasattr(client, "loop_stop"):
                    client.loop_stop()
                if hasattr(client, "disconnect"):
                    client.disconnect()
            except Exception:  # noqa: BLE001
                pass

    def drain(self, max_items: int = 50) -> list[MqttPayloadEnvelope]:
        """Drain up to `max_items` buffered MQTT envelopes in FIFO order."""
        items: list[MqttPayloadEnvelope] = []
        limit = max(1, int(max_items))
        while len(items) < limit:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def latest(self) -> MqttPayloadEnvelope | None:
        """Return most recently received `MqttPayloadEnvelope`, or None."""
        with self._lock:
            return self._latest


class ReplayWeightSource:
    """Deterministic hardware-free ESP32 MQTT payload generator for Digital Twin replay."""

    SCENARIO_KEYS: tuple[str, ...] = (
        "normal_agreement",
        "occlusion_tier2",
        "severe_occlusion_fusion",
        "hand_leaning",
        "foreign_object",
        "slot_conflict",
        "low_stock",
        "stock_out",
    )

    def __init__(
        self,
        shelf_id: str = "shelf_01",
        num_slots: int = 3,
        unit_weight_g: float = 350.0,
        slot_prefix: str = "slot",
    ) -> None:
        self.shelf_id = shelf_id
        self.num_slots = max(1, int(num_slots))
        self.unit_weight_g = float(unit_weight_g)
        self.slot_prefix = slot_prefix
        self._cursor: int = 0

    @property
    def slot_ids(self) -> tuple[str, ...]:
        return tuple(f"{self.slot_prefix}_{i + 1:02d}" for i in range(self.num_slots))

    def build_scenario_payload(self, scenario_key: str) -> dict[str, Any]:
        """Build an `.ino`-compatible JSON dict (plus per-slot weights) for `scenario_key`."""
        u = self.unit_weight_g
        s_ids = self.slot_ids

        # Default per-slot product distribution across 3 slots
        if scenario_key == "normal_agreement":
            counts = [2, 1, 1]  # Total = 4 cans
            std_g = 1.1
            settled = True
            extra_g = 0.0
        elif scenario_key in {"occlusion_tier2", "severe_occlusion_fusion"}:
            counts = [2, 2, 1]  # Total = 5 cans (slot_2 has 2 cans, 1 occluded in camera)
            std_g = 1.2
            settled = True
            extra_g = 0.0
        elif scenario_key == "hand_leaning":
            counts = [1, 1, 1]  # 3 cans + unstable hand press on slot_2 (+790g)
            std_g = 18.4
            settled = False
            extra_g = 790.0
        elif scenario_key == "foreign_object":
            counts = [1, 1, 1]  # 3 cans + 165g phone in slot_3
            std_g = 1.4
            settled = True
            extra_g = 165.0
        elif scenario_key == "slot_conflict":
            counts = [2, 2, 1]  # Slot_02 weight has 2 cans while vision sees 1
            std_g = 1.1
            settled = True
            extra_g = 0.0
        elif scenario_key == "low_stock":
            counts = [1, 0, 0]  # Total = 1 can
            std_g = 0.9
            settled = True
            extra_g = 0.0
        elif scenario_key == "stock_out":
            counts = [0, 0, 0]  # Total = 0 cans
            std_g = 0.4
            settled = True
            extra_g = 1.8
        else:
            raise ValueError(f"Unsupported replay scenario_key: {scenario_key!r}")

        # Pad or trim to match configured num_slots
        while len(counts) < self.num_slots:
            counts.append(0)
        counts = counts[: self.num_slots]

        slot_weights: dict[str, dict[str, Any]] = {}
        total_filt = 0.0
        for idx, s_id in enumerate(s_ids):
            c = counts[idx]
            slot_extra = 0.0
            slot_std = std_g
            slot_settled = settled
            if scenario_key == "hand_leaning" and idx == min(1, self.num_slots - 1):
                slot_extra = extra_g
            elif scenario_key == "foreign_object" and idx == self.num_slots - 1:
                slot_extra = extra_g
            elif scenario_key == "stock_out" and idx == 0:
                slot_extra = extra_g

            g_filt = round(c * u + slot_extra, 2)
            g_raw = round(g_filt + (0.6 if c > 0 else 0.2), 2)
            total_filt += g_filt
            slot_weights[s_id] = {
                "raw_grams": g_raw,
                "filtered_grams": g_filt,
                "std_grams": slot_std,
                "is_settled": slot_settled,
                "sensor_online": True,
            }

        return {
            "shelf_id": self.shelf_id,
            "raw_grams": round(total_filt + 1.2, 2),
            "filtered_grams": round(total_filt, 2),
            "std_grams": std_g,
            "is_settled": settled,
            "sensor_online": True,
            "slot_weights": slot_weights,
            "scenario_key": scenario_key,
            "timestamp": utc_now_iso(),
        }

    def next_payload(self, scenario_key: str | None = None) -> MqttPayloadEnvelope:
        """Generate the next ESP32 MQTT envelope (or a specific scenario if requested)."""
        if scenario_key is None:
            key = self.SCENARIO_KEYS[self._cursor % len(self.SCENARIO_KEYS)]
            self._cursor += 1
        else:
            key = scenario_key

        raw_dict = self.build_scenario_payload(key)
        json_str = json.dumps(raw_dict)
        topic = f"smart_shelf/{self.shelf_id}/weight"
        return parse_esp32_mqtt_message(
            topic=topic,
            payload=json_str,
            default_shelf_id=self.shelf_id,
        )
