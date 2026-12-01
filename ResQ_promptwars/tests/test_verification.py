"""Tests for Verification agent checks, rank stability, and end-to-end orchestrator smoke test."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
from shapely.geometry import box

from resq.agents import Verification
from resq.config import load_config
from resq.report.generator import generate_html_report, generate_pdf_report
from resq.schemas import AssessmentState, FloodExtent, ImpactSummary, Zone


def test_verification_checks_and_report_export(tmp_path: Path) -> None:
    cfg = load_config()
    poly = {"type": "Polygon", "coordinates": [[[85.88, 26.14], [85.90, 26.14], [85.90, 26.16], [85.88, 26.16], [85.88, 26.14]]]}
    zones = [
        Zone(
            zone_id=f"Z{i}",
            name=f"Zone {i}",
            centroid_lat=26.14 + 0.01 * i,
            centroid_lon=85.89,
            geometry_geojson=poly,
            area_km2=2.0,
            flooded_area_km2=1.0 / i,
            flooded_pct=50.0 / i,
            population_exposed_low=1000.0 / i,
            population_exposed_mid=1500.0 / i,
            population_exposed_high=2000.0 / i,
            feature_P=max(0.1, 1.0 - 0.15 * i),
            feature_D=max(0.1, 0.9 - 0.15 * i),
            feature_C=max(0.1, 0.8 - 0.12 * i),
            feature_U=0.5,
            feature_A=0.3,
            priority_score=round(0.9 - 0.12 * i, 3),
            rank=i,
        )
        for i in range(1, 6)
    ]
    state = AssessmentState(
        run_id="test_ver",
        aoi_name="Darbhanga",
        aoi_bbox=[85.85, 26.11, 85.94, 26.20],
        georef_mode_label="simulated_demo",
        flood_extent=FloodExtent(
            source_name="classical_ndwi",
            is_ml=False,
            method_label="classical, not ML",
            post_date="2024-10-13",
            cloud_cover_pct=0.8,
            flooded_area_km2=4.5,
            aoi_area_km2=80.0,
            flooded_pct=5.6,
            provenance="geometric_calc",
        ),
        impact_summary=ImpactSummary(
            aoi_area_km2=80.0,
            flooded_area_km2=4.5,
            flooded_pct=5.6,
            population_total=400000.0,
            population_exposed_low=5000.0,
            population_exposed_mid=7000.0,
            population_exposed_high=9500.0,
        ),
        zones=zones,
    )
    state = Verification.run(state, cfg, tmp_path)
    assert len(state.verification_findings) >= 6
    assert state.rank_stability_summary["n_runs"] == 200
    assert state.zones[0].rank_top3_stability is not None
    assert state.zones[0].rank_top3_stability >= 0.8

    html_p = generate_html_report(state, tmp_path / "report.html")
    pdf_p = generate_pdf_report(state, tmp_path / "report.pdf")
    assert html_p.exists() and html_p.stat().st_size > 1000
    assert pdf_p.exists() and pdf_p.stat().st_size > 1000
