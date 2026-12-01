"""Unit tests ensuring routes strictly avoid blocked/flooded edges."""

from __future__ import annotations

import networkx as nx

from resq.alloc.routes import compute_route
from resq.schemas import Zone


def test_route_avoids_blocked_edge_via_detour() -> None:
    # Diamond graph: 1 -> 2 -> 4 (direct, 2 min) vs 1 -> 3 -> 4 (detour, 8 min)
    G_full = nx.MultiDiGraph()
    G_full.add_node(1, x=85.89, y=26.13)
    G_full.add_node(2, x=85.90, y=26.13)
    G_full.add_node(3, x=85.89, y=26.15)
    G_full.add_node(4, x=85.90, y=26.15)
    G_full.add_edge(1, 2, length_m=500.0, travel_time_min=1.0)
    G_full.add_edge(2, 4, length_m=500.0, travel_time_min=1.0)
    G_full.add_edge(1, 3, length_m=2000.0, travel_time_min=4.0)
    G_full.add_edge(3, 4, length_m=2000.0, travel_time_min=4.0)

    # Remove flooded edge 2 -> 4
    G_passable = G_full.copy()
    G_passable.remove_edge(2, 4)

    poly = {"type": "Polygon", "coordinates": [[[85.895, 26.145], [85.905, 26.145], [85.905, 26.155], [85.895, 26.155], [85.895, 26.145]]]}
    zone = Zone(
        zone_id="Z1",
        name="Zone 1",
        centroid_lat=26.15,
        centroid_lon=85.90,
        geometry_geojson=poly,
        area_km2=1.0,
        flooded_area_km2=0.5,
        flooded_pct=50.0,
    )
    depot = {"id": "dep1", "lat": 26.13, "lon": 85.89}
    route = compute_route(G_full, G_passable, depot, zone, "supply_1", requires_road_access=True)
    assert route.reachable is True
    assert route.used_fallback_detour is True
    assert route.status == "detour"
    assert route.eta_min == 8.0
    # Must pass through node 3 (85.89, 26.15), never node 2 (85.90, 26.13)
    coords = route.geometry_geojson["coordinates"]
    assert [85.89, 26.15] in coords
    assert [85.90, 26.13] not in coords


def test_road_vehicle_unreachable_when_all_paths_blocked() -> None:
    G_full = nx.MultiDiGraph()
    G_full.add_node(1, x=85.89, y=26.13)
    G_full.add_node(2, x=85.90, y=26.15)
    G_full.add_edge(1, 2, length_m=1000.0, travel_time_min=2.0)

    G_passable = G_full.copy()
    G_passable.remove_edge(1, 2)

    poly = {"type": "Polygon", "coordinates": [[[85.895, 26.145], [85.905, 26.145], [85.905, 26.155], [85.895, 26.155], [85.895, 26.145]]]}
    zone = Zone(
        zone_id="Z1",
        name="Zone 1",
        centroid_lat=26.15,
        centroid_lon=85.90,
        geometry_geojson=poly,
        area_km2=1.0,
        flooded_area_km2=0.5,
        flooded_pct=50.0,
    )
    depot = {"id": "dep1", "lat": 26.13, "lon": 85.89}
    route = compute_route(G_full, G_passable, depot, zone, "supply_1", requires_road_access=True)
    assert route.reachable is False
    assert route.status == "unreachable"
