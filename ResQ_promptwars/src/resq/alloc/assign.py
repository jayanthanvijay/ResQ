"""Deterministic, explainable resource allocation with decaying slots, shortages, and what-if diff."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from resq.alloc.routes import compute_route
from resq.schemas import Allocation, Resource, RoutePlan, Shortage, WhatIfDiff, Zone

SLOT_WEIGHTS = (1.0, 0.5, 0.25)
PENALTY = 1e9


def compute_suitability(resource_type: str, zone: Zone, cfg: dict[str, Any]) -> float:
    sw_map = cfg["resources"]["suitability_weights"]
    w = sw_map.get(resource_type, {"P": 0.4, "D": 0.3, "C": 0.2, "U": 0.1, "A": 0.0})
    return float(
        w.get("P", 0.0) * zone.feature_P
        + w.get("D", 0.0) * zone.feature_D
        + w.get("C", 0.0) * zone.feature_C
        + w.get("U", 0.0) * zone.feature_U
        + w.get("A", 0.0) * zone.feature_A
    )


def requires_road_access(resource_type: str, cfg: dict[str, Any]) -> bool:
    sw = cfg["resources"]["suitability_weights"].get(resource_type, {})
    return bool(sw.get("requires_road_access", True))


def build_resources_from_config(cfg: dict[str, Any]) -> list[Resource]:
    return [
        Resource(
            resource_id=str(item["id"]),
            name=str(item["name"]),
            resource_type=str(item["type"]),
            depot_id=str(item["depot_id"]),
            capacity=float(item["capacity"]),
            available=bool(item.get("available", True)),
            provenance="simulated_demo",
        )
        for item in cfg["resources"]["inventory"]
    ]


def _zone_demand_for_type(zone: Zone, rtype: str) -> float:
    if rtype == "rescue_team":
        return float(zone.population_exposed_mid * 0.25 + zone.exposed_buildings * 5.0)
    if rtype == "medical_team":
        return float(zone.population_exposed_mid * 0.15 + zone.affected_facilities * 250.0)
    if rtype == "supply_vehicle":
        return float(zone.population_exposed_mid)
    if rtype == "temp_shelter":
        return float(zone.displaced_estimate_mid)
    return float(zone.population_exposed_mid * 0.20)


def _explain_allocation(
    r: Resource,
    z: Zone,
    suit: float,
    route: RoutePlan,
    slot_idx: int,
) -> list[str]:
    top_feat = max(
        [("exposure (P)", z.score_breakdown.get("P", 0.0)),
         ("damage (D)", z.score_breakdown.get("D", 0.0)),
         ("infrastructure impact (C)", z.score_breakdown.get("C", 0.0)),
         ("urgency (U)", z.score_breakdown.get("U", 0.0)),
         ("access difficulty (A)", z.score_breakdown.get("A", 0.0))],
        key=lambda x: x[1],
    )[0]
    reasons = [
        f"{z.zone_id} ranks #{z.rank} (priority S={z.priority_score:.3f}), driven primarily by {top_feat}.",
        f"{r.resource_type.replace('_', ' ').title()} suitability={suit:.2f} (slot weight {SLOT_WEIGHTS[slot_idx]:.2f}; DEMO ASSUMPTION).",
        (
            f"Passable route from {r.depot_id}: {route.distance_km:.2f} km, ETA {route.eta_min:.1f} min ({route.note})."
            if route.reachable
            else f"Direct road route blocked: {route.note}."
        ),
    ]
    if z.affected_facilities > 0 or z.affected_bridges > 0:
        reasons.append(
            f"Zone impacts {z.affected_facilities} critical hospital/shelter site(s) and {z.affected_bridges} bridge(s)."
        )
    return reasons


def solve_allocations(
    zones: list[Zone],
    resources: list[Resource],
    cfg: dict[str, Any],
    G_full: nx.MultiDiGraph,
    G_passable: nx.MultiDiGraph,
) -> tuple[list[Allocation], list[Shortage], list[RoutePlan]]:
    """Solve deterministic joint resource-to-zone-slot matching via linear_sum_assignment."""
    depots_by_id = {d["id"]: d for d in cfg["resources"]["depots"]}
    sorted_zones = sorted(zones, key=lambda z: (z.rank or 999, z.zone_id))
    avail_resources = sorted([r for r in resources if r.available], key=lambda r: r.resource_id)

    if not sorted_zones or not avail_resources:
        shortages = compute_shortages(sorted_zones, [], resources, cfg)
        return [], shortages, []

    # Build slots: 3 slots per zone
    slots: list[tuple[Zone, int]] = [(z, k) for z in sorted_zones for k in range(len(SLOT_WEIGHTS))]
    n_res = len(avail_resources)
    n_slots = len(slots)

    # Precompute routes per (depot_id, zone_id, req_road)
    route_cache: dict[tuple[str, str, bool], RoutePlan] = {}
    cost_matrix = np.full((n_res, n_slots), PENALTY, dtype=np.float64)
    val_matrix = np.zeros((n_res, n_slots), dtype=np.float64)
    suit_matrix = np.zeros((n_res, n_slots), dtype=np.float64)

    for i, res in enumerate(avail_resources):
        depot = depots_by_id.get(res.depot_id) or next(iter(depots_by_id.values()))
        req_road = requires_road_access(res.resource_type, cfg)
        for j, (zone, slot_k) in enumerate(slots):
            key = (depot["id"], zone.zone_id, req_road)
            if key not in route_cache:
                route_cache[key] = compute_route(
                    G_full,
                    G_passable,
                    depot,
                    zone,
                    resource_id=res.resource_id,
                    requires_road_access=req_road,
                )
            route = route_cache[key]
            suit = compute_suitability(res.resource_type, zone, cfg)
            suit_matrix[i, j] = suit
            if route.reachable and suit > 0.0:
                val = max(zone.priority_score, 1e-4) * suit * SLOT_WEIGHTS[slot_k]
                val_matrix[i, j] = val
                # Deterministic tie-break so identical scores stay strictly reproducible
                tie = 1e-9 * (i * n_slots + j)
                cost_matrix[i, j] = -val + tie

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    allocations: list[Allocation] = []
    routes_used: list[RoutePlan] = []

    for r_idx, c_idx in zip(row_ind, col_ind):
        if cost_matrix[r_idx, c_idx] >= PENALTY * 0.5:
            continue
        res = avail_resources[r_idx]
        zone, slot_k = slots[c_idx]
        depot = depots_by_id.get(res.depot_id) or next(iter(depots_by_id.values()))
        req_road = requires_road_access(res.resource_type, cfg)
        base_route = route_cache[(depot["id"], zone.zone_id, req_road)]
        route = base_route.model_copy(
            update={"route_id": f"route_{res.resource_id}_{zone.zone_id}", "resource_id": res.resource_id}
        )
        val = round(float(val_matrix[r_idx, c_idx]), 4)
        suit = float(suit_matrix[r_idx, c_idx])
        allocations.append(
            Allocation(
                allocation_id=f"alloc_{res.resource_id}_{zone.zone_id}_s{slot_k}",
                resource_id=res.resource_id,
                resource_name=res.name,
                resource_type=res.resource_type,
                zone_id=zone.zone_id,
                zone_name=zone.name,
                slot_index=slot_k,
                value=val,
                reasons=_explain_allocation(res, zone, suit, route, slot_k),
                route=route,
                status="RECOMMENDED",
                provenance="geometric_calc",
            )
        )
        routes_used.append(route)

    allocations.sort(key=lambda a: (-a.value, a.resource_id))
    shortages = compute_shortages(sorted_zones, allocations, resources, cfg)
    return allocations, shortages, routes_used


def compute_shortages(
    zones: list[Zone],
    allocations: list[Allocation],
    resources: list[Resource],
    cfg: dict[str, Any],
) -> list[Shortage]:
    cap_by_type: dict[str, float] = {}
    for r in resources:
        cap_by_type.setdefault(r.resource_type, r.capacity)
    for rt in ["rescue_team", "medical_team", "supply_vehicle", "temp_shelter"]:
        if rt not in cap_by_type:
            cap_by_type[rt] = 1000.0

    alloc_counts: dict[tuple[str, str], int] = {}
    for a in allocations:
        k = (a.zone_id, a.resource_type)
        alloc_counts[k] = alloc_counts.get(k, 0) + 1

    shortages: list[Shortage] = []
    top_rank_cutoff = max(3, len(zones) // 2)
    for z in zones:
        for rtype, cap in sorted(cap_by_type.items()):
            demand = _zone_demand_for_type(z, rtype)
            needed = int(math.ceil(demand / max(cap, 1.0))) if demand > 0.0 else 0
            got = alloc_counts.get((z.zone_id, rtype), 0)
            short = max(0, needed - got)
            cov = (got / needed) if needed > 0 else 1.0
            underserved = bool(z.rank <= top_rank_cutoff and needed > 0 and cov < 0.5)
            if short > 0 or underserved:
                shortages.append(
                    Shortage(
                        zone_id=z.zone_id,
                        zone_name=z.name,
                        resource_type=rtype,
                        demand=round(demand, 1),
                        capacity_per_unit=cap,
                        needed_units=needed,
                        allocated_units=got,
                        shortage_units=short,
                        underserved=underserved,
                        coverage_ratio=round(min(1.0, cov), 3),
                        provenance="geometric_calc",
                    )
                )
    return shortages


def compute_what_if(
    zones: list[Zone],
    baseline_allocs: list[Allocation],
    scenario_resources: list[Resource],
    cfg: dict[str, Any],
    G_full: nx.MultiDiGraph,
    G_passable: nx.MultiDiGraph,
) -> tuple[list[Allocation], list[Shortage], list[RoutePlan], WhatIfDiff]:
    """Re-run deterministic assignment on modified resource inventory and return diff."""
    scen_allocs, scen_shortages, scen_routes = solve_allocations(
        zones, scenario_resources, cfg, G_full, G_passable
    )
    base_val = round(sum(a.value for a in baseline_allocs), 4)
    scen_val = round(sum(a.value for a in scen_allocs), 4)
    delta = round(scen_val - base_val, 4)

    base_map = {a.resource_id: a for a in baseline_allocs}
    scen_map = {a.resource_id: a for a in scen_allocs}
    all_rids = sorted(set(base_map) | set(scen_map))

    changed_assignments: list[dict[str, Any]] = []
    changed_routes: list[dict[str, Any]] = []
    summary_lines: list[str] = []

    for rid in all_rids:
        ba = base_map.get(rid)
        sa = scen_map.get(rid)
        b_zone = ba.zone_id if ba else "UNASSIGNED"
        s_zone = sa.zone_id if sa else "UNASSIGNED"
        if b_zone != s_zone:
            changed_assignments.append(
                {
                    "resource_id": rid,
                    "resource_name": (ba or sa).resource_name,  # type: ignore[union-attr]
                    "baseline_zone": b_zone,
                    "scenario_zone": s_zone,
                    "value_delta": round((sa.value if sa else 0.0) - (ba.value if ba else 0.0), 4),
                }
            )
            changed_routes.append(
                {
                    "resource_id": rid,
                    "baseline_eta_min": ba.route.eta_min if (ba and ba.route) else None,
                    "scenario_eta_min": sa.route.eta_min if (sa and sa.route) else None,
                    "baseline_zone": b_zone,
                    "scenario_zone": s_zone,
                }
            )
            summary_lines.append(f"{rid}: {b_zone} -> {s_zone}")

    if not summary_lines:
        summary_lines.append("No assignment changes under this scenario.")

    diff = WhatIfDiff(
        baseline_total_value=base_val,
        scenario_total_value=scen_val,
        value_delta=delta,
        changed_assignments=changed_assignments,
        new_shortages=scen_shortages,
        changed_routes=changed_routes,
        summary_lines=summary_lines,
    )
    return scen_allocs, scen_shortages, scen_routes, diff
