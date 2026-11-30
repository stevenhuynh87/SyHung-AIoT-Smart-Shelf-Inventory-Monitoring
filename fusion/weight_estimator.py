"""Load-cell digital signal filtering, settling detection, and weight-based count estimation.

This module implements:
1. `WeightSignalFilter`: Median filter + Moving Average + Settling State Machine
   for raw HX711 gram readings.
2. `WeightCountEstimator`: Converts filtered weight W_t into estimated item count
   N_hat_w = round(W_t / w_p), normalized residual anomaly ratio r_w, and weight
   confidence C_w in [0, 1].
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from fusion.schemas import WeightReading


@dataclass(frozen=True)
class WeightEstimateResult:
    """Result of converting a load-cell reading into an inventory count estimate."""

    net_grams: float
    estimated_count: int
    residual_grams: float
    residual_ratio: float
    confidence: float
    is_settled: bool
    is_anomalous_multiple: bool


class WeightSignalFilter:
    """Two-stage Median + Moving Average digital filter with Settling State Machine.

    Designed to mirror the embedded filtering on ESP32 and filter simulated or
    raw MQTT weight streams on the edge gateway.
    """

    def __init__(
        self,
        median_window: int = 5,
        mean_window: int = 5,
        settle_std_threshold_g: float = 5.0,
        min_settled_samples: int = 3,
        shelf_id: str = "shelf_01",
    ) -> None:
        if median_window < 1 or mean_window < 1:
            raise ValueError("Window sizes must be >= 1.")
        if settle_std_threshold_g < 0:
            raise ValueError("settle_std_threshold_g must be non-negative.")
        self.median_window = int(median_window)
        self.mean_window = int(mean_window)
        self.settle_std_threshold_g = float(settle_std_threshold_g)
        self.min_settled_samples = max(1, int(min_settled_samples))
        self.shelf_id = shelf_id

        self._raw_buf: deque[float] = deque(maxlen=self.median_window)
        self._median_buf: deque[float] = deque(maxlen=self.mean_window)
        self._stable_streak: int = 0

    def reset(self) -> None:
        """Clear filter history and reset settling streak."""
        self._raw_buf.clear()
        self._median_buf.clear()
        self._stable_streak = 0

    def update(self, raw_grams: float, sensor_online: bool = True) -> WeightReading:
        """Ingest one raw gram measurement and return a filtered `WeightReading`."""
        val = float(raw_grams)
        if not math.isfinite(val):
            raise ValueError(f"raw_grams must be finite, got {raw_grams!r}")

        self._raw_buf.append(val)
        median_val = float(np.median(np.asarray(self._raw_buf, dtype=np.float64)))
        self._median_buf.append(median_val)

        med_arr = np.asarray(self._median_buf, dtype=np.float64)
        filtered_val = float(np.mean(med_arr))
        std_val = float(np.std(med_arr)) if len(med_arr) > 1 else 0.0

        if len(med_arr) >= min(2, self.mean_window) and std_val <= self.settle_std_threshold_g:
            self._stable_streak += 1
        elif len(med_arr) == 1 and self.min_settled_samples == 1:
            self._stable_streak = 1
        else:
            self._stable_streak = 0

        is_settled = self._stable_streak >= self.min_settled_samples
        return WeightReading(
            shelf_id=self.shelf_id,
            raw_grams=round(val, 2),
            filtered_grams=round(filtered_val, 2),
            std_grams=round(std_val, 3),
            is_settled=bool(is_settled),
            sensor_online=bool(sensor_online),
        )


class WeightCountEstimator:
    """Estimate product count and confidence from a load-cell `WeightReading`."""

    def __init__(
        self,
        unit_weight_g: float = 350.0,
        tare_offset_g: float = 0.0,
        zero_deadband_g: float = 35.0,
        max_residual_ratio: float = 0.22,
        settle_std_threshold_g: float = 5.0,
    ) -> None:
        if unit_weight_g <= 0:
            raise ValueError("unit_weight_g must be strictly positive.")
        self.unit_weight_g = float(unit_weight_g)
        self.tare_offset_g = float(tare_offset_g)
        self.zero_deadband_g = float(zero_deadband_g)
        self.max_residual_ratio = float(max_residual_ratio)
        self.settle_std_threshold_g = float(settle_std_threshold_g)

    def estimate(self, reading: WeightReading) -> WeightEstimateResult:
        """Compute N_hat_w, residual ratio r_w, and confidence C_w in [0, 1]."""
        if not reading.sensor_online:
            return WeightEstimateResult(
                net_grams=0.0,
                estimated_count=0,
                residual_grams=0.0,
                residual_ratio=1.0,
                confidence=0.0,
                is_settled=False,
                is_anomalous_multiple=True,
            )

        net_g = max(0.0, float(reading.filtered_grams) - self.tare_offset_g)
        if net_g <= self.zero_deadband_g:
            net_g = 0.0

        raw_ratio = net_g / self.unit_weight_g
        n_hat = int(max(0, round(raw_ratio)))
        expected_g = n_hat * self.unit_weight_g
        residual_g = abs(net_g - expected_g)
        residual_ratio = residual_g / self.unit_weight_g  # in [0.0, 0.5]

        is_anomalous = residual_ratio > self.max_residual_ratio

        # Confidence decays smoothly with residual mismatch and signal std
        # When residual_ratio == 0 -> match_score = 1.0; when residual_ratio == 0.5 -> 0.0
        match_score = max(0.0, 1.0 - 2.0 * residual_ratio)
        std_penalty = min(0.5, max(0.0, reading.std_grams / max(1.0, 2.0 * self.settle_std_threshold_g)))

        confidence = match_score * (1.0 - std_penalty)
        if not reading.is_settled:
            confidence *= 0.35
        if is_anomalous:
            confidence *= 0.55

        confidence = float(np.clip(confidence, 0.0, 1.0))
        return WeightEstimateResult(
            net_grams=round(net_g, 2),
            estimated_count=n_hat,
            residual_grams=round(residual_g, 2),
            residual_ratio=round(residual_ratio, 4),
            confidence=round(confidence, 4),
            is_settled=bool(reading.is_settled),
            is_anomalous_multiple=bool(is_anomalous),
        )
