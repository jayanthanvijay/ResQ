"""Deterministic emergency response routing on OSM road graph with flooded edges removed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from resq.geo.impact import nearest_node_fast
from resq.schemas import RoutePlan, Zone


def compute_route(
    G_full: nx.MultiDiGraph,
    G_passable: nx.MultiDiGraph,
    depot: dict[str, Any],
    zone: Zone,
    resource_id: str,
    requires_road_access: bool = True,
) -> RoutePlan:
    """Compute shortest travel-time route from depot to zone on G_passable (flooded edges removed)."""
    rid = f"route_{resource_id}_{zone.zone_id}"
    if G_passable.number_of_nodes() == 0:
        return RoutePlan(
            route_id=rid,
            resource_id=resource_id,
            depot_id=depot["id"],
            zone_id=zone.zone_id,
            reachable=False,
            status="unreachable",
            note="Road graph unavailable",
        )

    u = nearest_node_fast(G_passable, float(depot["lat"]), float(depot["lon"]))
    v = nearest_node_fast(G_passable, zone.centroid_lat, zone.centroid_lon)
    if u is None or v is None:
        return RoutePlan(
            route_id=rid,
            resource_id=resource_id,
            depot_id=depot["id"],
            zone_id=zone.zone_id,
            reachable=False,
            status="unreachable",
            note="No nearby road node",
        )

    # Check baseline (unflooded) shortest ETA to detect detours
    full_eta = None
    try:
        full_path = nx.shortest_path(G_full, u, v, weight="travel_time_min")
        full_eta = sum(
            float(min(G_full.get_edge_data(a, b).values(), key=lambda x: x.get("travel_time_min", 1e9)).get("travel_time_min", 0.0))
            for a, b in zip(full_path[:-1], full_path[1:])
        )
    except Exception:
        full_eta = None

    try:
        path = nx.shortest_path(G_passable, u, v, weight="travel_time_min")
        coords: list[list[float]] = []
        dist_m = 0.0
        eta_min = 0.0
        for node in path:
            nd = G_passable.nodes[node]
            coords.append([float(nd["x"]), float(nd["y"])])
        for a, b in zip(path[:-1], path[1:]):
            ed = G_passable.get_edge_data(a, b)
            best = min(ed.values(), key=lambda x: x.get("travel_time_min", 1e9))
            dist_m += float(best.get("length_m", best.get("length", 0.0)))
            eta_min += float(best.get("travel_time_min", 0.0))

        is_detour = bool(full_eta is not None and eta_min > full_eta * 1.03)
        return RoutePlan(
            route_id=rid,
            resource_id=resource_id,
            depot_id=depot["id"],
            zone_id=zone.zone_id,
            reachable=True,
            used_fallback_detour=is_detour,
            distance_km=round(dist_m / 1000.0, 3),
            eta_min=round(eta_min, 2),
            geometry_geojson={"type": "LineString", "coordinates": coords} if len(coords) >= 2 else None,
            status="detour" if is_detour else "ok",
            note=("Flood detour route (non-flooded edges only)" if is_detour else "Direct passable route"),
            provenance="geometric_calc",
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        # Fallback: for non-road-locked teams, try routing to closest reachable perimeter node from depot
        if not requires_road_access and u in G_passable:
            try:
                lengths = nx.single_source_dijkstra_path_length(G_passable, u, weight="travel_time_min")
                best_node = None
                best_dist_ll = float("inf")
                for cand in lengths:
                    nd = G_passable.nodes[cand]
                    d2 = (float(nd["y"]) - zone.centroid_lat) ** 2 + (float(nd["x"]) - zone.centroid_lon) ** 2
                    if d2 < best_dist_ll:
                        best_dist_ll = d2
                        best_node = cand
                if best_node is not None and best_node != u:
                    path = nx.shortest_path(G_passable, u, best_node, weight="travel_time_min")
                    coords = [[float(G_passable.nodes[n]["x"]), float(G_passable.nodes[n]["y"])] for n in path]
                    dist_m = sum(
                        float(min(G_passable.get_edge_data(a, b).values(), key=lambda x: x.get("travel_time_min", 1e9)).get("length_m", 0.0))
                        for a, b in zip(path[:-1], path[1:])
                    )
                    eta_min = float(lengths[best_node])
                    return RoutePlan(
                        route_id=rid,
                        resource_id=resource_id,
                        depot_id=depot["id"],
                        zone_id=zone.zone_id,
                        reachable=True,
                        used_fallback_detour=True,
                        distance_km=round(dist_m / 1000.0, 3),
                        eta_min=round(eta_min, 2),
                        geometry_geojson={"type": "LineString", "coordinates": coords} if len(coords) >= 2 else None,
                        status="detour",
                        note="Road cut off near zone; routed to nearest flood-perimeter staging node",
                        provenance="geometric_calc",
                    )
            except Exception:
                pass
        return RoutePlan(
            route_id=rid,
            resource_id=resource_id,
            depot_id=depot["id"],
            zone_id=zone.zone_id,
            reachable=False,
            status="unreachable",
            note="Unreachable on non-flooded road graph",
            provenance="geometric_calc",
        )


def export_routes_geojson(routes: list[RoutePlan], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features = []
    for r in routes:
        if r.geometry_geojson is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": r.geometry_geojson,
                "properties": {
                    "route_id": r.route_id,
                    "resource_id": r.resource_id,
                    "depot_id": r.depot_id,
                    "zone_id": r.zone_id,
                    "status": r.status,
                    "distance_km": r.distance_km,
                    "eta_min": r.eta_min,
                    "used_fallback_detour": r.used_fallback_detour,
                    "note": r.note,
                    "provenance": r.provenance,
                },
            }
        )
    out_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2), encoding="utf-8")
    return out_path
