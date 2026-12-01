"""End-to-end offline smoke test of the 6-agent pipeline on synthetic temp fixtures."""

from __future__ import annotations

from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import osmnx as ox
import geopandas as gpd
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Point, box

from resq.config import load_config
from resq.orchestrator import rerun_planning_from_cache, run_assessment
from resq.alloc.assign import compute_what_if


def test_end_to_end_pipeline_smoke(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config()
    cache_dir = tmp_path / "cache"
    sat_dir = cache_dir / "sat"
    demo_dir = tmp_path / "demo"
    inputs_dir = tmp_path / "inputs"
    runs_dir = tmp_path / "runs"
    (demo_dir / "visdrone").mkdir(parents=True)
    sat_dir.mkdir(parents=True)
    inputs_dir.mkdir(parents=True)

    # 1. Synthetic S2 pre & post rasters (64x64, UTM EPSG:32645) over Darbhanga bbox
    bbox = [85.85, 26.11, 85.94, 26.20]
    w, s, e, n = bbox
    tr = from_bounds(385000, 2888000, 394000, 2898000, 64, 64)
    bands = ("B02", "B03", "B04", "B08", "B8A", "B11", "B12", "SCL")

    pre_arr = np.full((8, 64, 64), 1000.0, dtype=np.float32)
    pre_arr[3] = 2500.0  # NIR high -> dry land
    pre_arr[7] = 4.0     # vegetation SCL
    with rasterio.open(
        sat_dir / "s2_pre.tif", "w", driver="GTiff", height=64, width=64, count=8, dtype="float32", crs="EPSG:32645", transform=tr
    ) as dst:
        dst.write(pre_arr)
        dst.descriptions = bands

    post_arr = pre_arr.copy()
    # Flooded central 20x20 patch: Green high, NIR low
    post_arr[1, 16:44, 16:44] = 2200.0
    post_arr[3, 16:44, 16:44] = 800.0
    post_arr[7, 16:44, 16:44] = 6.0
    with rasterio.open(
        sat_dir / "s2_post.tif", "w", driver="GTiff", height=64, width=64, count=8, dtype="float32", crs="EPSG:32645", transform=tr
    ) as dst:
        dst.write(post_arr)
        dst.descriptions = bands

    # 2. WorldPop toy raster over bbox
    wp_tr = from_bounds(w, s, e, n, 10, 10)
    with rasterio.open(
        cache_dir / "worldpop_aoi.tif", "w", driver="GTiff", height=10, width=10, count=1, dtype="float32", crs="EPSG:4326", transform=wp_tr
    ) as dst:
        dst.write(np.full((10, 10), 500.0, dtype=np.float32), 1)

    # 3. Synthetic OSM road graph + buildings + hospitals + bridges
    G = nx.MultiDiGraph(crs="EPSG:4326")
    pts = [(1, 85.893, 26.121), (2, 85.899, 26.135), (3, 85.895, 26.155), (4, 85.910, 26.165), (5, 85.875, 26.150)]
    for nid, lon, lat in pts:
        G.add_node(nid, x=lon, y=lat)
    for a, b in [(1, 2), (2, 3), (3, 4), (2, 5), (5, 3)]:
        p1, p2 = Point(G.nodes[a]["x"], G.nodes[a]["y"]), Point(G.nodes[b]["x"], G.nodes[b]["y"])
        geom = LineString([p1, p2])
        G.add_edge(a, b, length=1800.0, highway="primary", geometry=geom)
        G.add_edge(b, a, length=1800.0, highway="primary", geometry=LineString([p2, p1]))
    ox.save_graphml(G, cache_dir / "osm_roads.graphml")

    gpd.GeoDataFrame(
        {"osmid": ["b1", "b2"]},
        geometry=[box(85.885, 26.145, 85.887, 26.147), box(85.920, 26.185, 85.922, 26.187)],
        crs="EPSG:4326",
    ).to_file(cache_dir / "osm_buildings.gpkg", driver="GPKG")
    gpd.GeoDataFrame({"name": ["Test Hospital"]}, geometry=[Point(85.899, 26.135)], crs="EPSG:4326").to_file(
        cache_dir / "osm_hospitals.gpkg", driver="GPKG"
    )
    gpd.GeoDataFrame({"name": ["Test School"], "amenity": ["school"]}, geometry=[Point(85.890, 26.150)], crs="EPSG:4326").to_file(
        cache_dir / "osm_shelters.gpkg", driver="GPKG"
    )
    gpd.GeoDataFrame({"name": ["Test Bridge"]}, geometry=[Point(85.895, 26.155)], crs="EPSG:4326").to_file(
        cache_dir / "osm_bridges.gpkg", driver="GPKG"
    )

    # 4. Synthetic tiny UAV video (10 frames)
    vpath = demo_dir / "visdrone" / "visdrone_demo.mp4"
    vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for i in range(10):
        img = np.full((240, 320, 3), 80, dtype=np.uint8)
        cv2.rectangle(img, (40 + i * 5, 80), (90 + i * 5, 130), (200, 200, 200), -1)
        vw.write(img)
    vw.release()

    # Patch config paths & run assessment without real YOLO weights download
    cfg["paths"]["cache_dir"] = str(cache_dir)
    cfg["paths"]["demo_dir"] = str(demo_dir)
    cfg["paths"]["inputs_dir"] = str(inputs_dir)
    cfg["paths"]["runs_dir"] = str(runs_dir)
    cfg["uav"]["frame_stride"] = 5

    import yaml

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Monkeypatch YOLO loader with lightweight mock detector to keep smoke test fast & offline
    class DummyBoxes:
        def __init__(self):
            import torch
            self.xyxy = torch.tensor([[50.0, 80.0, 95.0, 130.0]])
            self.conf = torch.tensor([0.82])
            self.cls = torch.tensor([3])
            self.id = torch.tensor([1])

        def __len__(self):
            return 1

    class DummyRes:
        names = {3: "car"}
        boxes = DummyBoxes()

    class DummyModel:
        def track(self, *args, **kwargs):
            return [DummyRes()]

    monkeypatch.setattr(
        "resq.models.detector.load_uav_detector",
        lambda _cfg: (DummyModel(), "mock-visdrone", False, []),
    )

    state, gcache = run_assessment(config_path=cfg_path, force_classical_flood=True, run_id="smoke_test")
    assert state.run_id == "smoke_test"
    assert state.georef_mode_label == "simulated_demo"
    assert len(state.detections) >= 1
    assert state.flood_extent is not None and state.flood_extent.method_label == "classical, not ML"
    assert state.impact_summary is not None and state.impact_summary.population_exposed_high <= state.impact_summary.population_total
    assert len(state.zones) >= 1
    assert len(state.allocations) >= 1
    assert Path(state.report_html_path).exists()
    assert Path(state.report_pdf_path).exists()
    assert Path(state.detections_geojson_path).exists()
    assert Path(state.detections_csv_path).exists()
    assert Path(state.routes_geojson_path).exists()

    # Fast what-if scenario: Medical Team 1 unavailable
    scen_res = [r.model_copy(update={"available": r.resource_id != "medical_1"}) for r in state.resources]
    _, _, _, diff = compute_what_if(state.zones, state.allocations, scen_res, cfg, gcache["G_full"], gcache["G_passable"])
    assert diff.scenario_total_value <= diff.baseline_total_value + 1e-9

    # Fast re-run from cache
    re_state = rerun_planning_from_cache(state, runs_dir / "smoke_test", cfg, resources_override=scen_res)
    assert len(re_state.allocations) <= len(state.allocations)
