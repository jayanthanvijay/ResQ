"""Zone clustering (500m cells -> 6-10 zones) and multi-criteria priority scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
from pyproj import CRS, Transformer
from scipy.cluster.hierarchy import fcluster, linkage
from shapely.geometry import Point, box, mapping
from shapely.ops import unary_union

from resq.geo.georef import utm_crs_for_latlon
from resq.geo.impact import _shortest_path_metrics, area_weighted_zonal_sum
from resq.schemas import (
    BuildingDamageRecord,
    Detection,
    FacilityStatus,
    FloodExtent,
    RainfallContext,
    Zone,
)
from resq.config import resolve_path


def build_and_rank_zones(
    cfg: dict[str, Any],
    flood_wgs: gpd.GeoDataFrame,
    flood_extent: FloodExtent,
    building_damage: list[BuildingDamageRecord],
    facilities: list[FacilityStatus],
    detections: list[Detection],
    rainfall: RainfallContext,
    G_passable: nx.MultiDiGraph,
    edges_utm: gpd.GeoDataFrame,
    mask_variants_paths: dict[str, str],
    weights_override: dict[str, float] | None = None,
    urgency_override: float | None = None,
) -> list[Zone]:
    """Grid AOI into 500m cells, keep flood/exposure cells, cluster into 6-10 zones, score & rank."""
    bbox = cfg["aoi"]["bbox"]
    w, s, e, n = bbox
    utm_crs: CRS = utm_crs_for_latlon((s + n) / 2.0, (w + e) / 2.0)
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    to_wgs = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

    x0, y0 = to_utm.transform(w, s)
    x1, y1 = to_utm.transform(e, n)
    minx, maxx = min(x0, x1), max(x0, x1)
    miny, maxy = min(y0, y1), max(y0, y1)

    p_cfg = cfg["prioritisation"]
    cell_m = float(p_cfg.get("cell_size_m", 500.0))
    min_zones = int(p_cfg.get("min_zones", 6))
    max_zones = int(p_cfg.get("max_zones", 10))
    disp_frac = float(p_cfg.get("displaced_fraction", 0.35))

    flood_utm = flood_wgs.to_crs(utm_crs) if not flood_wgs.empty else gpd.GeoDataFrame(geometry=[], crs=utm_crs)
    flood_union = unary_union(flood_utm.geometry) if not flood_utm.empty else None

    # Pre-project building points, facilities, detections to UTM
    exp_blds = [b for b in building_damage if b.flood_exposed]
    exp_pts = [Point(*to_utm.transform(b.lon, b.lat)) for b in exp_blds]
    all_pts = [Point(*to_utm.transform(b.lon, b.lat)) for b in building_damage]
    det_pts = [
        Point(*to_utm.transform(d.lon, d.lat))
        for d in detections
        if d.lat is not None and d.lon is not None
    ]
    blocked_edges_utm = edges_utm[edges_utm["flooded"]] if (not edges_utm.empty and "flooded" in edges_utm.columns) else gpd.GeoDataFrame(geometry=[], crs=utm_crs)

    # Build grid cells
    cells = []
    xs = np.arange(minx, maxx, cell_m)
    ys = np.arange(miny, maxy, cell_m)
    for gx in xs:
        for gy in ys:
            cpoly = box(float(gx), float(gy), float(min(gx + cell_m, maxx)), float(min(gy + cell_m, maxy)))
            f_area = float(cpoly.intersection(flood_union).area) if (flood_union is not None and not flood_union.is_empty and cpoly.intersects(flood_union)) else 0.0
            n_exp_b = sum(1 for pt in exp_pts if cpoly.contains(pt))
            n_det = sum(1 for pt in det_pts if cpoly.contains(pt))
            b_road = 0.0
            if not blocked_edges_utm.empty:
                sub = blocked_edges_utm[blocked_edges_utm.intersects(cpoly)]
                if not sub.empty:
                    b_road = float(sub.geometry.intersection(cpoly).length.sum())
            if f_area > 0.0 or n_exp_b > 0 or n_det > 0 or b_road > 0.0:
                cells.append((cpoly, float(cpoly.centroid.x), float(cpoly.centroid.y)))

    # Fallback: if zero active cells, take central grid cells around AOI center
    if not cells:
        cx_m, cy_m = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        for gx in xs:
            for gy in ys:
                cpoly = box(float(gx), float(gy), float(min(gx + cell_m, maxx)), float(min(gy + cell_m, maxy)))
                if math.hypot(cpoly.centroid.x - cx_m, cpoly.centroid.y - cy_m) <= 2000.0:
                    cells.append((cpoly, float(cpoly.centroid.x), float(cpoly.centroid.y)))

    # Deterministic hierarchical clustering into k in [min_zones, max_zones]
    n_cells = len(cells)
    target_k = min(max_zones, max(min_zones, min(8, n_cells)))
    if n_cells <= 1:
        labels = np.ones(n_cells, dtype=int)
    elif n_cells <= target_k:
        labels = np.arange(1, n_cells + 1, dtype=int)
    else:
        coords = np.array([[c[1], c[2]] for c in cells], dtype=np.float64)
        Z = linkage(coords, method="ward")
        labels = fcluster(Z, t=target_k, criterion="maxclust")

    # Group cells by cluster label and sort deterministically by centroid (north->south, west->east)
    grouped: dict[int, list[Any]] = {}
    for (cpoly, _, _), lbl in zip(cells, labels):
        grouped.setdefault(int(lbl), []).append(cpoly)

    zone_geoms_utm = [unary_union(polys) for polys in grouped.values()]
    zone_geoms_utm.sort(key=lambda g: (-round(g.centroid.y, 1), round(g.centroid.x, 1)))

    # Load variant flood polygons & WorldPop once
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    wp_path = cache_dir / "worldpop_aoi.tif"
    variant_gdfs: dict[str, gpd.GeoDataFrame] = {}
    for k_var in ["low", "mid", "high"]:
        vp = mask_variants_paths.get(k_var)
        if vp and Path(vp).exists():
            vg = gpd.read_file(vp)
            variant_gdfs[k_var] = vg.to_crs(utm_crs) if not vg.empty else gpd.GeoDataFrame(geometry=[], crs=utm_crs)
        else:
            variant_gdfs[k_var] = flood_utm

    fac_utm_pts = [(f, Point(*to_utm.transform(f.lon, f.lat))) for f in facilities]
    depots = cfg["resources"]["depots"]

    raw_zones: list[dict[str, Any]] = []
    for zi, z_utm in enumerate(zone_geoms_utm, start=1):
        z_wgs_gdf = gpd.GeoDataFrame(geometry=[z_utm], crs=utm_crs).to_crs("EPSG:4326")
        z_wgs = z_wgs_gdf.geometry.iloc[0]
        c_lon, c_lat = to_wgs.transform(z_utm.centroid.x, z_utm.centroid.y)
        area_km2 = float(z_utm.area / 1e6)
        f_area_km2 = (
            float(z_utm.intersection(flood_union).area / 1e6)
            if (flood_union is not None and not flood_union.is_empty and z_utm.intersects(flood_union))
            else 0.0
        )
        f_pct = (f_area_km2 / max(area_km2, 1e-6)) * 100.0

        tot_b = sum(1 for pt in all_pts if z_utm.contains(pt))
        exp_b = sum(1 for pt in exp_pts if z_utm.contains(pt))
        exp_b_pct = (exp_b / max(tot_b, 1)) * 100.0 if tot_b else 0.0
        uav_cnt = sum(1 for pt in det_pts if z_utm.contains(pt))

        b_road_km = 0.0
        if not blocked_edges_utm.empty:
            sub = blocked_edges_utm[blocked_edges_utm.intersects(z_utm)]
            if not sub.empty:
                b_road_km = float(sub.geometry.intersection(z_utm).length.sum() / 1000.0)

        z_buf = z_utm.buffer(200.0)
        aff_fac = sum(1 for f, pt in fac_utm_pts if f.facility_type in ("hospital", "shelter") and f.potentially_inaccessible and z_buf.contains(pt))
        aff_br = sum(1 for f, pt in fac_utm_pts if f.facility_type == "bridge" and f.affected_by_flood and z_buf.contains(pt))

        pop_total_z = area_weighted_zonal_sum(wp_path, z_wgs_gdf)
        pop_vars = []
        for k_var in ["low", "mid", "high"]:
            vg_utm = variant_gdfs[k_var]
            if vg_utm.empty:
                pop_vars.append(0.0)
                continue
            inter = vg_utm.geometry.intersection(z_utm)
            inter = inter[~inter.is_empty]
            if inter.empty:
                pop_vars.append(0.0)
            else:
                igdf_wgs = gpd.GeoDataFrame(geometry=list(inter), crs=utm_crs).to_crs("EPSG:4326")
                pop_vars.append(min(pop_total_z, area_weighted_zonal_sum(wp_path, igdf_wgs)))
        pop_vars.sort()
        pop_low, pop_mid, pop_high = pop_vars[0], pop_vars[1], pop_vars[2]

        # Nearest depot reachability on passable graph
        best_depot_id = None
        best_eta = None
        best_dist = None
        reachable = False
        for dep in depots:
            ok, d_km, eta_m = _shortest_path_metrics(G_passable, dep["lat"], dep["lon"], c_lat, c_lon)
            if ok and (best_eta is None or eta_m < best_eta):
                reachable = True
                best_eta = eta_m
                best_dist = d_km
                best_depot_id = dep["id"]

        raw_zones.append(
            {
                "zone_id": f"Z{zi}",
                "name": f"Zone {zi} ({c_lat:.3f}N, {c_lon:.3f}E)",
                "centroid_lat": round(float(c_lat), 6),
                "centroid_lon": round(float(c_lon), 6),
                "geometry_geojson": mapping(z_wgs),
                "area_km2": round(area_km2, 3),
                "flooded_area_km2": round(f_area_km2, 3),
                "flooded_pct": round(f_pct, 2),
                "total_buildings": tot_b,
                "exposed_buildings": exp_b,
                "exposed_buildings_pct": round(exp_b_pct, 2),
                "blocked_road_km": round(b_road_km, 3),
                "affected_facilities": aff_fac,
                "affected_bridges": aff_br,
                "population_total": round(pop_total_z, 1),
                "population_exposed_low": round(pop_low, 1),
                "population_exposed_mid": round(pop_mid, 1),
                "population_exposed_high": round(pop_high, 1),
                "displaced_estimate_mid": round(pop_mid * disp_frac, 1),
                "rainfall_72h_mm": rainfall.prev_72h_mm,
                "road_reachable": reachable,
                "nearest_depot_id": best_depot_id,
                "nearest_depot_eta_min": best_eta,
                "nearest_depot_dist_km": best_dist,
                "uav_detections_count": uav_cnt,
            }
        )

    # Normalize features 0..1 across zones & compute S
    w_cfg = dict(p_cfg["weights"])
    if weights_override:
        w_cfg.update(weights_override)
    w_sum = sum(float(v) for v in w_cfg.values()) or 1.0
    weights = {k: float(v) / w_sum for k, v in w_cfg.items()}

    max_log_pop = max([math.log1p(z["population_exposed_mid"]) for z in raw_zones] or [1.0])
    if max_log_pop <= 0.0:
        max_log_pop = 1.0
    max_b_exp = max([z["exposed_buildings"] for z in raw_zones] or [1])
    rain_norm = float(p_cfg.get("urgency_rain_72h_norm_mm", 150.0))
    growth_norm = float(p_cfg.get("flood_growth_norm_pct", 50.0))

    zones: list[Zone] = []
    for rz in raw_zones:
        p_pop = math.log1p(rz["population_exposed_mid"]) / max_log_pop
        p_bld = rz["exposed_buildings"] / max(max_b_exp, 1)
        feat_P = min(1.0, max(0.0, 0.7 * p_pop + 0.3 * p_bld))

        feat_D = min(1.0, max(0.0, 0.5 * min(1.0, rz["flooded_pct"] / 50.0) + 0.5 * min(1.0, rz["exposed_buildings_pct"] / 50.0)))
        feat_C = min(
            1.0,
            max(
                0.0,
                rz["affected_facilities"] * 0.35 + rz["affected_bridges"] * 0.20 + min(1.0, rz["blocked_road_km"] / 2.0) * 0.45,
            ),
        )
        if urgency_override is not None:
            feat_U = min(1.0, max(0.0, float(urgency_override)))
        else:
            u_growth = min(1.0, max(0.0, flood_extent.flood_growth_pct) / max(growth_norm, 1.0))
            u_rain = min(1.0, max(0.0, rainfall.prev_72h_mm) / max(rain_norm, 1.0))
            feat_U = min(1.0, max(0.0, 0.6 * u_growth + 0.4 * u_rain))

        if not rz["road_reachable"]:
            feat_A = 1.0
        else:
            eta_norm = min(1.0, (rz["nearest_depot_eta_min"] or 0.0) / 30.0)
            blk_norm = min(1.0, rz["blocked_road_km"] / 2.0)
            feat_A = min(0.95, max(0.0, 0.55 * eta_norm + 0.45 * blk_norm))

        score = (
            weights["P"] * feat_P
            + weights["D"] * feat_D
            + weights["C"] * feat_C
            + weights["U"] * feat_U
            + weights["A"] * feat_A
        )
        breakdown = {
            "P": round(weights["P"] * feat_P, 4),
            "D": round(weights["D"] * feat_D, 4),
            "C": round(weights["C"] * feat_C, 4),
            "U": round(weights["U"] * feat_U, 4),
            "A": round(weights["A"] * feat_A, 4),
        }
        zones.append(
            Zone(
                **rz,
                feature_P=round(feat_P, 4),
                feature_D=round(feat_D, 4),
                feature_C=round(feat_C, 4),
                feature_U=round(feat_U, 4),
                feature_A=round(feat_A, 4),
                priority_score=round(score, 4),
                score_breakdown=breakdown,
                provenance="geometric_calc",
                confidence="MEDIUM" if flood_extent.provenance != "simulated_demo" else "LOW",
            )
        )

    zones.sort(key=lambda z: (-z.priority_score, z.zone_id))
    for r_idx, z in enumerate(zones, start=1):
        z.rank = r_idx
    return zones
