"""Event-Triggered Edge Vision and Disagreement-Aware Fusion Orchestrator (RQ3).

Connects incoming load-cell streams (from ESP32 MQTT or Hardware-Free Simulator)
with the two-tier `ShelfVisionDetector` and `DisagreementFusionEngine`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from fusion.disagreement_fusion import DisagreementFusionEngine, FusionConfig
from fusion.schemas import FusionDecision, VisionEstimate, WeightReading
from fusion.weight_estimator import WeightSignalFilter


@dataclass
class PipelineStats:
    """Telemetry counters demonstrating RQ3 event-triggered compute savings."""

    total_weight_samples: int = 0
    triggered_vision_calls: int = 0
    tier2_verification_calls: int = 0
    skipped_idle_frames: int = 0

    @property
    def vision_reduction_ratio(self) -> float:
        """Fraction of weight cycles where redundant vision inference was avoided."""
        if self.total_weight_samples <= 0:
            return 0.0
        return round(self.skipped_idle_frames / self.total_weight_samples, 4)


class SmartShelfPipeline:
    """Event-triggered pipeline coordinating Weight, Two-Tier Vision, and Fusion."""

    def __init__(
        self,
        fusion_config: FusionConfig | None = None,
        weight_trigger_delta_g: float = 75.0,
        shelf_id: str = "shelf_01",
    ) -> None:
        self.shelf_id = shelf_id
        self.engine = DisagreementFusionEngine(fusion_config)
        self.signal_filter = WeightSignalFilter(shelf_id=shelf_id)
        self.weight_trigger_delta_g = float(weight_trigger_delta_g)

        self._last_triggered_weight_g: float | None = None
        self._last_decision: FusionDecision | None = None
        self._last_vision: VisionEstimate | None = None
        self.stats = PipelineStats()

    @staticmethod
    def parse_mqtt_weight_payload(payload: str | bytes | dict[str, Any]) -> WeightReading:
        """Parse an MQTT JSON payload from ESP32 into a `WeightReading`."""
        if isinstance(payload, (str, bytes)):
            data = json.loads(payload)
        elif isinstance(payload, dict):
            data = payload
        else:
            raise TypeError(f"Unsupported MQTT payload type: {type(payload)!r}")
        return WeightReading.from_dict(data)

    def should_trigger_vision(self, reading: WeightReading, force: bool = False) -> bool:
        """Event-triggered gate (RQ3): decide whether a weight reading requires camera inference."""
        if force or self._last_triggered_weight_g is None or self._last_decision is None:
            return True
        delta_g = abs(reading.filtered_grams - self._last_triggered_weight_g)
        if delta_g >= self.weight_trigger_delta_g and reading.is_settled:
            return True
        # Also trigger if a large transient spike occurs while unsettled
        if delta_g >= self.weight_trigger_delta_g * 1.5 and not reading.is_settled:
            return True
        return False

    def step(
        self,
        weight: WeightReading,
        tier1_vision_fn: Callable[[], VisionEstimate],
        tier2_vision_fn: Callable[[], VisionEstimate] | None = None,
        force_vision: bool = False,
        scenario_name: str | None = None,
    ) -> tuple[FusionDecision, VisionEstimate]:
        """Process one sensor cycle with event-triggered vision and two-tier verification."""
        self.stats.total_weight_samples += 1

        if self.should_trigger_vision(weight, force=force_vision) or self._last_vision is None:
            self.stats.triggered_vision_calls += 1
            tier1_est = tier1_vision_fn()
            self._last_triggered_weight_g = weight.filtered_grams

            captured_tier2: list[VisionEstimate] = []

            def _wrapped_tier2() -> VisionEstimate:
                if tier2_vision_fn is None:
                    return tier1_est
                self.stats.tier2_verification_calls += 1
                t2 = tier2_vision_fn()
                captured_tier2.append(t2)
                return t2

            decision = self.engine.fuse(
                vision=tier1_est,
                weight=weight,
                re_infer_fn=_wrapped_tier2 if tier2_vision_fn is not None else None,
                scenario_name=scenario_name,
            )
            active_vision = captured_tier2[-1] if captured_tier2 else tier1_est
            self._last_vision = active_vision
            self._last_decision = decision
            return decision, active_vision

        # Idle weight cycle: reuse cached vision without running GPU/CPU detector
        self.stats.skipped_idle_frames += 1
        decision = self.engine.fuse(
            vision=self._last_vision,
            weight=weight,
            re_infer_fn=None,
            scenario_name=scenario_name,
        )
        self._last_decision = decision
        return decision, self._last_vision
