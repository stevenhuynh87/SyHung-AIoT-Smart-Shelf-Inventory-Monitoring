"""Sprint 04 Weight State Machine and Change-Point Event Detection (Delta-W & CUSUM).

Implements:
1. `ScaleState` (`IDLE -> DISTURBED -> SETTLING -> STABLE`) with configurable
   hysteresis, settle std threshold, and time-based debounce (1.5s - 3.0s).
2. `CusumChangeDetector`: Two-sided Cumulative Sum (CUSUM) change-point detector
   comparing against fixed-threshold delta-W detection.
3. `WeightEventStateMachine`: Combines the 4-state settling machine with
   `PICKUP` / `RESTOCK` event emission once the signal stabilizes after disturbance.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal


class ScaleState(str, Enum):
    """Four-phase finite state machine for shelf load-cell settling."""

    IDLE = "IDLE"
    DISTURBED = "DISTURBED"
    SETTLING = "SETTLING"
    STABLE = "STABLE"


class WeightEventType(str, Enum):
    """Inventory action inferred from settled weight change."""

    NONE = "NONE"
    PICKUP = "PICKUP"
    RESTOCK = "RESTOCK"


@dataclass(frozen=True)
class WeightStateMachineConfig:
    """Configuration for Sprint 04 State Machine, Debounce, Hysteresis, and CUSUM."""

    # Hysteresis thresholds for disturbance entry vs exit
    disturb_delta_g: float = 20.0
    hysteresis_quiet_g: float = 8.0

    # Settling stability & time debounce (Sprint 04 requires 1.5s - 3.0s)
    settle_std_threshold_g: float = 5.0
    settle_duration_s: float = 2.0

    # Event classification threshold
    min_event_delta_g: float = 30.0
    detection_mode: Literal["fixed", "cusum", "hybrid"] = "hybrid"

    # Two-sided CUSUM parameters (slack k, decision boundary h)
    cusum_k_g: float = 8.0
    cusum_h_g: float = 35.0

    def __post_init__(self) -> None:
        if self.disturb_delta_g <= self.hysteresis_quiet_g:
            raise ValueError("disturb_delta_g must be strictly greater than hysteresis_quiet_g (hysteresis gap).")
        if not (1.5 <= self.settle_duration_s <= 3.0):
            raise ValueError("settle_duration_s must be within [1.5, 3.0] seconds per Sprint 04 spec.")
        if self.min_event_delta_g <= 0:
            raise ValueError("min_event_delta_g must be positive.")


@dataclass(frozen=True)
class WeightStateStep:
    """Output snapshot emitted at each sample step of `WeightEventStateMachine`."""

    timestamp_s: float
    filtered_grams: float
    std_grams: float
    state: ScaleState
    baseline_grams: float
    delta_from_baseline_g: float
    cusum_pos_g: float
    cusum_neg_g: float
    cusum_triggered: bool
    event: WeightEventType
    event_delta_g: float


class CusumChangeDetector:
    """Two-sided Cumulative Sum (CUSUM) detector for positive/negative weight shifts.

    Tracks:
        S_t^+ = max(0, S_{t-1}^+ + (x_t - mu_0) - k)
        S_t^- = max(0, S_{t-1}^- - (x_t - mu_0) - k)
    Triggers when S_t^+ > h (restock candidate) or S_t^- > h (pickup candidate).
    """

    def __init__(self, k_g: float = 8.0, h_g: float = 35.0, baseline_g: float = 0.0) -> None:
        if k_g < 0 or h_g <= 0:
            raise ValueError("CUSUM requires k_g >= 0 and h_g > 0.")
        self.k_g = float(k_g)
        self.h_g = float(h_g)
        self.baseline_g = float(baseline_g)
        self.s_pos: float = 0.0
        self.s_neg: float = 0.0

    def reset(self, new_baseline_g: float | None = None) -> None:
        """Reset cumulative sums and optionally update reference baseline mu_0."""
        if new_baseline_g is not None:
            self.baseline_g = float(new_baseline_g)
        self.s_pos = 0.0
        self.s_neg = 0.0

    def update(self, value_g: float) -> tuple[bool, WeightEventType, float, float]:
        """Update CUSUM statistics with one weight sample."""
        x = float(value_g)
        if not math.isfinite(x):
            raise ValueError(f"value_g must be finite, got {value_g!r}")

        diff = x - self.baseline_g
        self.s_pos = max(0.0, self.s_pos + diff - self.k_g)
        self.s_neg = max(0.0, self.s_neg - diff - self.k_g)

        if self.s_pos >= self.h_g and self.s_pos >= self.s_neg:
            return True, WeightEventType.RESTOCK, self.s_pos, self.s_neg
        if self.s_neg >= self.h_g and self.s_neg > self.s_pos:
            return True, WeightEventType.PICKUP, self.s_pos, self.s_neg
        return False, WeightEventType.NONE, self.s_pos, self.s_neg


class WeightEventStateMachine:
    """Four-state load-cell FSM (`IDLE -> DISTURBED -> SETTLING -> STABLE`) with event detection."""

    def __init__(self, config: WeightStateMachineConfig | None = None, initial_baseline_g: float = 0.0) -> None:
        self.config = config or WeightStateMachineConfig()
        self.state: ScaleState = ScaleState.IDLE
        self.baseline_g: float = float(initial_baseline_g)
        self._cusum = CusumChangeDetector(
            k_g=self.config.cusum_k_g,
            h_g=self.config.cusum_h_g,
            baseline_g=self.baseline_g,
        )
        self._settling_start_s: float | None = None
        self._prev_filtered_g: float = self.baseline_g
        self._initialized: bool = False

    def reset(self, baseline_g: float = 0.0) -> None:
        """Reset state machine back to IDLE with a clean baseline."""
        self.state = ScaleState.IDLE
        self.baseline_g = float(baseline_g)
        self._cusum.reset(self.baseline_g)
        self._settling_start_s = None
        self._prev_filtered_g = self.baseline_g
        self._initialized = False

    def _is_disturbed(self, filtered_g: float, std_g: float, cusum_triggered: bool) -> bool:
        """Check entry condition from IDLE/STABLE into DISTURBED."""
        step_delta = abs(filtered_g - self._prev_filtered_g)
        baseline_delta = abs(filtered_g - self.baseline_g)
        std_high = std_g > self.config.settle_std_threshold_g

        if self.config.detection_mode == "fixed":
            return std_high or step_delta >= self.config.disturb_delta_g or baseline_delta >= self.config.disturb_delta_g
        if self.config.detection_mode == "cusum":
            return std_high or cusum_triggered
        # hybrid: fast fixed step reaction + sensitive CUSUM drift/shift catch
        return std_high or step_delta >= self.config.disturb_delta_g or cusum_triggered

    def _is_quiet(self, filtered_g: float, std_g: float) -> bool:
        """Check Hysteresis exit condition (signal locally steady regardless of old baseline)."""
        step_delta = abs(filtered_g - self._prev_filtered_g)
        return std_g <= self.config.settle_std_threshold_g and step_delta <= self.config.hysteresis_quiet_g

    def update(self, timestamp_s: float, filtered_grams: float, std_grams: float) -> WeightStateStep:
        """Advance the FSM by one filtered sample and emit `PICKUP`/`RESTOCK` on `STABLE` entry."""
        t = float(timestamp_s)
        w = float(filtered_grams)
        s = float(std_grams)
        if not (math.isfinite(t) and math.isfinite(w) and math.isfinite(s)):
            raise ValueError("timestamp_s, filtered_grams, and std_grams must be finite.")

        if not self._initialized:
            self._prev_filtered_g = w
            self.baseline_g = w
            self._cusum.reset(w)
            self._initialized = True

        cusum_hit, _, s_pos, s_neg = self._cusum.update(w)
        disturbed = self._is_disturbed(w, s, cusum_hit)
        quiet = self._is_quiet(w, s)

        emitted_event = WeightEventType.NONE
        emitted_delta = 0.0

        if self.state == ScaleState.IDLE:
            if disturbed:
                self.state = ScaleState.DISTURBED
                self._settling_start_s = None

        elif self.state == ScaleState.DISTURBED:
            if quiet:
                self.state = ScaleState.SETTLING
                self._settling_start_s = t

        elif self.state == ScaleState.SETTLING:
            if not quiet:
                # Bounce back to DISTURBED if hand/vibration interrupts settling (debounce reset)
                self.state = ScaleState.DISTURBED
                self._settling_start_s = None
            elif self._settling_start_s is not None and (t - self._settling_start_s) >= self.config.settle_duration_s:
                self.state = ScaleState.STABLE
                delta = w - self.baseline_g
                if abs(delta) >= self.config.min_event_delta_g:
                    emitted_event = WeightEventType.RESTOCK if delta > 0 else WeightEventType.PICKUP
                    emitted_delta = round(delta, 2)
                # Commit new stable baseline and reset CUSUM accumulators
                self.baseline_g = w
                self._cusum.reset(w)
                self._settling_start_s = None

        elif self.state == ScaleState.STABLE:
            # STABLE is a one-tick commit state; transition to DISTURBED on new load or return to IDLE
            if disturbed:
                self.state = ScaleState.DISTURBED
                self._settling_start_s = None
            else:
                self.state = ScaleState.IDLE

        self._prev_filtered_g = w
        return WeightStateStep(
            timestamp_s=round(t, 3),
            filtered_grams=round(w, 2),
            std_grams=round(s, 3),
            state=self.state,
            baseline_grams=round(self.baseline_g, 2),
            delta_from_baseline_g=round(w - self.baseline_g, 2),
            cusum_pos_g=round(s_pos, 2),
            cusum_neg_g=round(s_neg, 2),
            cusum_triggered=bool(cusum_hit),
            event=emitted_event,
            event_delta_g=emitted_delta,
        )
