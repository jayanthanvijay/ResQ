"""Tests for deterministic resource allocation, resource-removal monotonicity, and SQLite approvals."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from resq.alloc.approval import apply_approvals_to_allocations, record_approval
from resq.alloc.assign import build_resources_from_config, compute_what_if, solve_allocations
from resq.config import load_config
from resq.schemas import Zone


def _make_toy_graph_and_zones() -> tuple[nx.MultiDiGraph, list[Zone]]:
    G = nx.MultiDiGraph()
    G.add_node(1, x=85.89, y=26.13)
    G.add_node(2, x=85.90, y=26.14)
    G.add_node(3, x=85.91, y=26.15)
    G.add_edge(1, 2, length_m=1500.0, travel_time_min=4.0)
    G.add_edge(2, 1, length_m=1500.0, travel_time_min=4.0)
    G.add_edge(2, 3, length_m=1500.0, travel_time_min=4.0)
    G.add_edge(3, 2, length_m=1500.0, travel_time_min=4.0)

    poly = {"type": "Polygon", "coordinates": [[[85.89, 26.13], [85.91, 26.13], [85.91, 26.15], [85.89, 26.15], [85.89, 26.13]]]}
    zones = [
        Zone(
            zone_id="Z1",
            name="Zone 1",
            centroid_lat=26.14,
            centroid_lon=85.90,
            geometry_geojson=poly,
            area_km2=2.0,
            flooded_area_km2=1.2,
            flooded_pct=60.0,
            exposed_buildings=40,
            population_exposed_mid=4000.0,
            displaced_estimate_mid=1400.0,
            feature_P=0.9,
            feature_D=0.8,
            feature_C=0.7,
            feature_U=0.5,
            feature_A=0.3,
            priority_score=0.75,
            rank=1,
            score_breakdown={"P": 0.27, "D": 0.20, "C": 0.14, "U": 0.08, "A": 0.03},
        ),
        Zone(
            zone_id="Z2",
            name="Zone 2",
            centroid_lat=26.15,
            centroid_lon=85.91,
            geometry_geojson=poly,
            area_km2=2.0,
            flooded_area_km2=0.4,
            flooded_pct=20.0,
            exposed_buildings=10,
            population_exposed_mid=1000.0,
            displaced_estimate_mid=350.0,
            feature_P=0.4,
            feature_D=0.3,
            feature_C=0.2,
            feature_U=0.2,
            feature_A=0.1,
            priority_score=0.29,
            rank=2,
            score_breakdown={"P": 0.12, "D": 0.075, "C": 0.04, "U": 0.03, "A": 0.01},
        ),
    ]
    return G, zones


def test_allocation_determinism_and_monotonicity() -> None:
    cfg = load_config()
    G, zones = _make_toy_graph_and_zones()
    resources = build_resources_from_config(cfg)

    alloc1, short1, _ = solve_allocations(zones, resources, cfg, G, G)
    alloc2, short2, _ = solve_allocations(zones, resources, cfg, G, G)
    assert [(a.resource_id, a.zone_id, a.value) for a in alloc1] == [
        (a.resource_id, a.zone_id, a.value) for a in alloc2
    ]
    assert len(alloc1) == min(len(resources), 3 * len(zones))

    # Property test: removing ANY resource never increases total value
    base_total = sum(a.value for a in alloc1)
    for rem_idx in range(len(resources)):
        scen_res = [r.model_copy(update={"available": (idx != rem_idx)}) for idx, r in enumerate(resources)]
        _, _, _, diff = compute_what_if(zones, alloc1, scen_res, cfg, G, G)
        assert diff.scenario_total_value <= base_total + 1e-9
        assert diff.value_delta <= 1e-9


def test_sqlite_approval_persistence(tmp_path: Path) -> None:
    cfg = load_config()
    G, zones = _make_toy_graph_and_zones()
    resources = build_resources_from_config(cfg)
    allocs, _, _ = solve_allocations(zones, resources, cfg, G, G)

    db = tmp_path / "approvals.db"
    target = allocs[0]
    ts = record_approval(db, "run_1", target.allocation_id, "APPROVED", "Commander Rao")
    assert ts
    reloaded = apply_approvals_to_allocations(db, "run_1", allocs)
    assert reloaded[0].status == "APPROVED"
    assert reloaded[0].approver == "Commander Rao"
