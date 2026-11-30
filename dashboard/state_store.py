"""Thread-safe state store and JSONL event logger for the Smart Shelf Dashboard.

Maintains a bounded ring buffer of `(FusionDecision, VisionEstimate, WeightReading)`
records and provides DataFrame / dictionary views for real-time visualization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any

import pandas as pd

from fusion.schemas import FusionDecision, ShelfAlert, VisionEstimate, WeightReading


@dataclass(frozen=True)
class ShelfStateRecord:
    """Combined snapshot of decision, vision estimate, and weight reading at step t."""

    step_index: int
    decision: FusionDecision
    vision: VisionEstimate
    weight: WeightReading

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "decision": self.decision.to_dict(),
            "vision": self.vision.to_dict(),
            "weight": self.weight.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShelfStateRecord:
        return cls(
            step_index=int(data.get("step_index", 0)),
            decision=FusionDecision.from_dict(data["decision"]),
            vision=VisionEstimate.from_dict(data["vision"]),
            weight=WeightReading.from_dict(data["weight"]),
        )


class ShelfStateStore:
    """Thread-safe ring buffer with optional append-only JSONL persistence."""

    def __init__(
        self,
        max_records: int = 200,
        jsonl_path: str | Path | None = None,
    ) -> None:
        if max_records < 1:
            raise ValueError("max_records must be >= 1.")
        self.max_records = int(max_records)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._records: deque[ShelfStateRecord] = deque(maxlen=self.max_records)
        self._step_counter: int = 0
        self._lock = threading.Lock()

    def append(
        self,
        decision: FusionDecision,
        vision: VisionEstimate,
        weight: WeightReading,
    ) -> ShelfStateRecord:
        """Record a new fusion cycle snapshot and optionally persist to JSONL."""
        with self._lock:
            self._step_counter += 1
            record = ShelfStateRecord(
                step_index=self._step_counter,
                decision=decision,
                vision=vision,
                weight=weight,
            )
            self._records.append(record)

            if self.jsonl_path is not None:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

            return record

    def clear(self) -> None:
        """Clear in-memory records and reset counter."""
        with self._lock:
            self._records.clear()
            self._step_counter = 0

    def latest(self) -> ShelfStateRecord | None:
        """Return the most recent `ShelfStateRecord` or None if empty."""
        with self._lock:
            return self._records[-1] if self._records else None

    def history(self) -> list[ShelfStateRecord]:
        """Return a list of all buffered records in chronological order."""
        with self._lock:
            return list(self._records)

    def alerts(self, limit: int = 50) -> list[ShelfAlert]:
        """Return most recent alerts across buffered decisions (newest first)."""
        with self._lock:
            collected: list[ShelfAlert] = []
            for rec in reversed(self._records):
                for alert in reversed(rec.decision.alerts):
                    collected.append(alert)
                    if len(collected) >= limit:
                        return collected
            return collected

    def to_dataframe(self) -> pd.DataFrame:
        """Convert buffered history into a tidy pandas DataFrame for Plotly charts."""
        records = self.history()
        if not records:
            return pd.DataFrame(
                columns=[
                    "step_index",
                    "timestamp",
                    "scenario_name",
                    "shelf_id",
                    "vision_count",
                    "weight_count",
                    "final_count",
                    "disagreement_score",
                    "vision_confidence",
                    "weight_confidence",
                    "weight_grams",
                    "std_grams",
                    "is_settled",
                    "residual_ratio",
                    "disagreement_type",
                    "verification_triggered",
                    "active_tier",
                    "shelf_status",
                    "event_type",
                    "delta_count",
                    "latency_ms",
                    "explanation",
                ]
            )

        rows: list[dict[str, Any]] = []
        for rec in records:
            d = rec.decision
            v = rec.vision
            w = rec.weight
            rows.append(
                {
                    "step_index": rec.step_index,
                    "timestamp": d.timestamp,
                    "scenario_name": d.scenario_name or "live",
                    "shelf_id": d.shelf_id,
                    "vision_count": d.vision_count,
                    "weight_count": d.weight_count,
                    "final_count": d.final_count,
                    "disagreement_score": d.disagreement_score,
                    "vision_confidence": d.vision_confidence,
                    "weight_confidence": d.weight_confidence,
                    "weight_grams": d.weight_grams,
                    "std_grams": w.std_grams,
                    "is_settled": w.is_settled,
                    "residual_ratio": d.residual_ratio,
                    "disagreement_type": d.disagreement_type.value,
                    "verification_triggered": d.verification_triggered,
                    "active_tier": d.active_tier,
                    "shelf_status": d.shelf_status.value,
                    "event_type": d.event_type,
                    "delta_count": d.delta_count,
                    "latency_ms": v.latency_ms,
                    "explanation": d.explanation,
                }
            )
        return pd.DataFrame(rows)

    def load_jsonl(self, path: str | Path | None = None) -> int:
        """Load historical records from a JSONL file into the ring buffer."""
        target = Path(path) if path is not None else self.jsonl_path
        if target is None or not target.exists():
            return 0
        loaded = 0
        with self._lock:
            for line in target.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = ShelfStateRecord.from_dict(json.loads(line))
                self._records.append(rec)
                self._step_counter = max(self._step_counter, rec.step_index)
                loaded += 1
        return loaded
