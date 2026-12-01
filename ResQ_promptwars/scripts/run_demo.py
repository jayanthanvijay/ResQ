#!/usr/bin/env python3
"""Run the complete end-to-end ResQ assessment demo from cached/fetched data."""

from __future__ import annotations

import argparse
from pathlib import Path

from resq.orchestrator import run_assessment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end ResQ flood assessment and response pipeline.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--classical-flood", action="store_true", help="Force classical NDWI fallback")
    parser.add_argument("--run-id", type=str, default=None, help="Optional explicit run ID")
    args = parser.parse_args()

    state, _ = run_assessment(
        config_path=args.config,
        force_classical_flood=args.classical_flood,
        run_id=args.run_id,
    )
    imp = state.impact_summary
    fe = state.flood_extent
    print(f"=== ResQ Run Complete: {state.run_id} ({state.mode.upper()}) ===")
    print(f"AOI: {state.aoi_name} | Georef mode: {state.georef_mode_label}")
    print(f"UAV detector: {state.uav_detector_used} ({state.uav_fps_measured} FPS) | Detections: {len(state.detections)}")
    if fe:
        print(f"Flood extent: {fe.flooded_area_km2:.2f} km2 ({fe.flooded_pct:.1f}%) via {fe.source_name} [{fe.method_label}]")
    if imp:
        print(f"Exposed buildings: {imp.exposed_buildings_count}/{imp.total_buildings} ({imp.exposed_buildings_pct:.1f}%)")
        print(f"Blocked roads: {imp.blocked_road_km:.2f}/{imp.total_road_km:.2f} km")
        print(f"Est. people potentially exposed: {imp.population_exposed_low:,.0f} - {imp.population_exposed_high:,.0f}")
    print(f"Zones ranked: {len(state.zones)} | Allocations: {len(state.allocations)} | Shortages: {len(state.shortages)}")
    print(f"Verification: {state.overall_confidence} | Report HTML: {state.report_html_path}")


if __name__ == "__main__":
    main()
