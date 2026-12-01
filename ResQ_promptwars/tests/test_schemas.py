"""Tests for Pydantic schemas, provenance tags, and inter-agent messages."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from resq.messages import append_message
from resq.schemas import (
    Allocation,
    AssessmentState,
    BBoxPx,
    Detection,
    FloodExtent,
    FramePose,
    Resource,
    Zone,
)


def test_detection_and_provenance_validation() -> None:
    det = Detection(
        detection_id="det_1",
        frame_idx=0,
        timestamp_s=0.0,
        class_name="car",
        normalized_class="vehicle",
        confidence=0.88,
        bbox_px=BBoxPx(x1=10, y1=20, x2=50, y2=60),
        track_id=1,
        lat=26.15,
        lon=85.89,
        georef_status="simulated_demo",
        model_name="visdrone-yolo11s",
        provenance="model_inference",
        coord_provenance="simulated_demo",
    )
    assert det.provenance == "model_inference"
    assert det.coord_provenance == "simulated_demo"

    with pytest.raises(ValidationError):
        Detection(
            detection_id="bad",
            frame_idx=0,
            timestamp_s=0.0,
            class_name="car",
            normalized_class="vehicle",
            confidence=0.5,
            bbox_px=BBoxPx(x1=0, y1=0, x2=1, y2=1),
            provenance="made_up",  # type: ignore[arg-type]
        )


def test_assessment_state_roundtrip_json() -> None:
    state = AssessmentState(run_id="test_run", aoi_name="Darbhanga", aoi_bbox=[85.85, 26.11, 85.94, 26.20])
    state.frame_poses.append(FramePose(frame_idx=0, timestamp_s=0.0, georef_status="unavailable"))
    state.flood_extent = FloodExtent(
        source_name="classical_ndwi",
        is_ml=False,
        method_label="classical, not ML",
        flooded_area_km2=4.2,
        aoi_area_km2=80.0,
        flooded_pct=5.25,
    )
    state.zones.append(
        Zone(
            zone_id="Z1",
            name="Zone 1",
            centroid_lat=26.15,
            centroid_lon=85.89,
            geometry_geojson={"type": "Polygon", "coordinates": [[[85.88, 26.14], [85.90, 26.14], [85.90, 26.16], [85.88, 26.16], [85.88, 26.14]]]},
            area_km2=2.0,
            flooded_area_km2=1.0,
            flooded_pct=50.0,
            priority_score=0.75,
            rank=1,
        )
    )
    state.resources.append(
        Resource(resource_id="rescue_1", name="Rescue Team 1", resource_type="rescue_team", depot_id="depot_1", capacity=1200.0)
    )
    state.allocations.append(
        Allocation(
            allocation_id="alloc_1",
            resource_id="rescue_1",
            resource_name="Rescue Team 1",
            resource_type="rescue_team",
            zone_id="Z1",
            zone_name="Zone 1",
            slot_index=0,
            value=0.75,
            reasons=["Highest priority zone"],
        )
    )
    append_message(state, "ImageInterpretation", "Verification", "GATE_RESULT", "Checks ok")
    raw = state.model_dump_json()
    reloaded = AssessmentState.model_validate_json(raw)
    assert reloaded.run_id == "test_run"
    assert reloaded.allocations[0].status == "RECOMMENDED"
    assert reloaded.messages[0].message_id == "msg_0001"
