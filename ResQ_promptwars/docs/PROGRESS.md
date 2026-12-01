# ResQ Build Progress

## Current Snapshot
- **Stopped per user request** to commit and push existing codebase to `https://github.com/jayanthanvijay/ResQ`.
- **Hardware/OS**: Apple M4, 10 CPUs, 16 GB RAM, macOS 26.5.1 arm64.
- **Python Environment**: Python `3.11.18` provisioned via `uv` in `.venv` (`torch 2.15.0` MPS=`True`, `ultralytics 8.4.224`, `terratorch 1.2.11`, `onnxruntime 1.32.0`, `geopandas 1.2.0`, `osmnx 2.1.2`, `streamlit 1.67.0`, `fpdf2 2.9.0`).

## Completed & Verified
- **Config & Schemas**: `configs/config.yaml` (Darbhanga, Bihar 2024 Flood AOI), `src/resq/schemas.py`, `src/resq/messages.py`, `src/resq/config.py`.
- **Georeferencing & Evaluation**: `src/resq/geo/georef.py`, `src/resq/geo/eval_georef.py`, `scripts/eval_georef.py`.
- **Models**: `src/resq/models/detector.py` (VisDrone YOLO11s -> COCO fallback + ByteTrack + H.264 `avc1` annotated video + GeoJSON/CSV), `src/resq/models/flood.py` (Prithvi -> classical Sentinel-2 NDWI `"classical, not ML"` -> `simulated_demo`).
- **Spatial Impact & Allocation**: `src/resq/geo/impact.py`, `src/resq/alloc/prioritise.py`, `src/resq/alloc/routes.py`, `src/resq/alloc/assign.py`, `src/resq/alloc/approval.py`.
- **Agents, Orchestrator, Reports & Dashboard**: All 6 agents (`ImageInterpretation`, `DamageAnalysis`, `SpatialReasoning`, `Prioritisation`, `ResponsePlanning`, `Verification`), `src/resq/orchestrator.py`, `src/resq/report/generator.py` (HTML + PDF), `scripts/run_demo.py`, `scripts/bench_edge.py`, `app/streamlit_app.py`.
- **Unit & Smoke Tests**: **14/14 tests passed** (`pytest tests/ -v`, run before final docs edits).
- **Partially Cached Locally (gitignored under `data/cache/`)**: Darbhanga pre/post Sentinel-2 L2A COGs (`s2_pre.tif`, `s2_post.tif`), WorldPop window (`worldpop_aoi.tif`), Open-Meteo rainfall (`rainfall.json`), and raw OSMnx Overpass JSONs (`data/cache/osmnx_http/`).

## Remaining to Resume Later
1. Finish extracting/caching `osm_roads.graphml`, `osm_buildings.gpkg`, `osm_hospitals.gpkg`, `osm_shelters.gpkg`, `osm_bridges.gpkg`, VisDrone frames, and `visdrone-yolo11s` weights via `scripts/fetch_data.py`.
2. Run `.venv/bin/python scripts/run_demo.py` on the cached Darbhanga dataset and verify live Streamlit dashboard in browser.
3. Run `.venv/bin/python scripts/bench_edge.py` and write `README.md` with measured benchmark/georef numbers.
