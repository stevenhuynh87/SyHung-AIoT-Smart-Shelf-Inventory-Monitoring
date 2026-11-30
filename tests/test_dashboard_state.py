"""Unit tests for Dashboard State Store, Simulator, and Frame Annotation (`dashboard/` & `vision/`)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from dashboard.simulator import SCENARIO_CATALOG, SmartShelfSimulator
from dashboard.state_store import ShelfStateStore
from fusion.pipeline_service import SmartShelfPipeline
from fusion.schemas import DisagreementType, ShelfStatus
from vision.detector_service import ShelfVisionDetector


def test_state_store_persistence_and_dataframe(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "decisions.jsonl"
    store = ShelfStateStore(max_records=5, jsonl_path=jsonl_file)
    pipeline = SmartShelfPipeline()
    sim = SmartShelfSimulator(pipeline=pipeline, store=store, labeling_dir=Path("data/labeling"))

    records = sim.run_full_demo_sequence()
    assert len(records) == 7
    # max_records=5 ring buffer retains the most recent 5 records
    assert len(store.history()) == 5
    assert jsonl_file.exists()

    df = store.to_dataframe()
    assert len(df) == 5
    assert {"vision_count", "weight_count", "final_count", "disagreement_type"}.issubset(df.columns)
    assert len(store.alerts()) >= 3

    # Reload into a new store with larger capacity
    store2 = ShelfStateStore(max_records=20, jsonl_path=jsonl_file)
    loaded_count = store2.load_jsonl()
    assert loaded_count == 7
    assert store2.latest() is not None
    assert store2.latest().step_index == 7


def test_simulator_scenarios_and_frame_annotation() -> None:
    store = ShelfStateStore(max_records=50)
    pipeline = SmartShelfPipeline()
    sim = SmartShelfSimulator(pipeline=pipeline, store=store, labeling_dir=Path("data/labeling"))

    r_norm = sim.run_scenario("normal_agreement")
    assert r_norm.decision.final_count == 4
    assert r_norm.decision.disagreement_type == DisagreementType.AGREEMENT
    assert r_norm.decision.shelf_status == ShelfStatus.NORMAL

    r_t2 = sim.run_scenario("occlusion_tier2")
    assert r_t2.decision.verification_triggered is True
    assert r_t2.decision.active_tier == 2
    assert r_t2.decision.final_count == 5

    r_occ = sim.run_scenario("severe_occlusion_fusion")
    assert r_occ.decision.disagreement_type == DisagreementType.VISION_OCCLUSION_SUSPECTED
    assert r_occ.decision.final_count == 5

    r_lean = sim.run_scenario("hand_leaning")
    assert r_lean.decision.disagreement_type == DisagreementType.WEIGHT_UNSTABLE
    assert r_lean.decision.final_count == 3

    r_for = sim.run_scenario("foreign_object")
    assert r_for.decision.disagreement_type == DisagreementType.FOREIGN_OBJECT_OR_LEANING
    assert r_for.decision.final_count == 3

    r_low = sim.run_scenario("low_stock")
    assert r_low.decision.final_count == 1
    assert r_low.decision.shelf_status == ShelfStatus.LOW_STOCK

    r_out = sim.run_scenario("stock_out")
    assert r_out.decision.final_count == 0
    assert r_out.decision.shelf_status == ShelfStatus.STOCK_OUT

    # Verify OpenCV frame annotation works on both real image and synthetic array
    synthetic_img = np.zeros((400, 600, 3), dtype=np.uint8)
    rgb = ShelfVisionDetector.annotate_frame(
        image=r_for.vision.image_path or synthetic_img,
        estimate=r_for.vision,
        final_count=r_for.decision.final_count,
        disagreement_text=r_for.decision.disagreement_type.value,
    )
    assert isinstance(rgb, np.ndarray)
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert len(SCENARIO_CATALOG) == 7
