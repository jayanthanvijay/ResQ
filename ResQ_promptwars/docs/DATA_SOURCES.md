# ResQ Data Sources

Chosen Prototype AOI: **Darbhanga District, Bihar, India** (`bbox = [85.85, 26.11, 85.94, 26.20]`, ~8.9 km × 10.0 km, Bagmati–Kamla river floodplain & urban core; October 2024 post-monsoon flood event).

## Why Darbhanga, Bihar (2024) was selected
Evaluated four major Indian flood events on Microsoft Planetary Computer STAC (`Vijayawada Sep 2024`, `Chennai Dec 2023`, `Assam/Kaziranga Jul 2024`, `Darbhanga/Bihar Oct 2024`):
- Vijayawada Sep 2024 had **100.0% AOI cloud cover** on all Sentinel-2 L2A post-event acquisitions (`2024-09-01` to `2024-09-21`).
- **Darbhanga, Bihar** provides **0.0% AOI cloud cover** pre-event (`2024-05-01`, `T45RUK`, 0.8% surface water) and **0.8% AOI cloud cover** post-event (`2024-10-13`, `T45RUK`, 5.7% surface water, plus `2024-10-18` `T45RUJ` at 12.0% water), **plus** Sentinel-1 RTC SAR pairs (`2024-06-23` pre, `2024-10-09` & `2024-10-18` post), rich urban/floodplain OSM infrastructure (4,782 road nodes, 12,173 road edges, 70 bridges, hospitals, 14+ schools/community centres), and ~439,184 WorldPop residents in the AOI window.

## Dataset Inventory

| Dataset | Use in ResQ | Licence | Acquisition Method | Mode | Source / Endpoint |
|---|---|---|---|---|---|
| UAV video/images, telemetry (`telemetry.csv`/`.SRT`/EXIF), `camera.yaml`, `checkpoints.csv` | Object detection, tracking, georeferencing, UAV damage/flood seg | User-owned (when supplied) | Read from `inputs/` | **MANUAL** (falls back to **DEMO MODE** if absent) | `inputs/` |
| Sentinel-2 L2A COGs (`B02,B03,B04,B08,B8A,B11,B12,SCL`) | Pre/post flood extent (`Prithvi`, `ml4floods`, `NDWI`) & nadir RGB | Copernicus Open Data | STAC search + `planetary_computer.sign` windowed rasterio read | **AUTOMATIC** (`data/cache/sat/`) | `https://planetarycomputer.microsoft.com/api/stac/v1` |
| Sentinel-1 RTC COGs (`vv`, `vh`) | Cloud-penetrating SAR flood extent (Otsu dB diff) | Copernicus Open Data | STAC search + `planetary_computer.sign` windowed rasterio read | **AUTOMATIC** (`data/cache/sat/`) | `https://planetarycomputer.microsoft.com/api/stac/v1` |
| Copernicus GFM SAR Flood Extent | Precomputed operational SAR flood polygons/rasters | Copernicus Open Data | REST API Bearer token (`api.gfm.eodc.eu/v2`) or portal export | **MANUAL / CREDENTIALS** (stop & ask user) | `https://portal.gfm.eodc.eu` |
| Open-Meteo Archive & Forecast API | Previous 24 h / 72 h & next 72 h rainfall for urgency `U` | `CC BY 4.0` (free non-commercial) | HTTP GET JSON at AOI & zone centroids | **AUTOMATIC** (`data/cache/rainfall.json`) | `https://archive-api.open-meteo.com/v1/archive` & `https://api.open-meteo.com/v1/forecast` |
| WorldPop 100 m Constrained India (`ind_ppp_2020_UNadj_constrained.tif`) | Zonal population exposure range | `CC BY 4.0` | Windowed COG read over AOI bbox via `rasterio` | **AUTOMATIC** (`data/cache/worldpop_aoi.tif`) | `https://data.source.coop/wfp/wp-pop-icunadj/ind/ind_ppp_2020_UNadj_constrained.tif` (fallback `data.worldpop.org`) |
| OpenStreetMap Roads, Bridges, Hospitals, Buildings, Shelters | Road graph, blockage, accessibility, footprints, candidate shelters | `ODbL 1.0` (`© OpenStreetMap contributors`) | `osmnx` / Overpass mirrors, cached to GraphML + GeoPackage | **AUTOMATIC** (`data/cache/osm_*`) | Overpass API (`overpass-api.de`, `overpass.kumi.systems`, `maps.mail.ru`) |
| Candidate / Simulated Shelters | Shelter accessibility fallback | `ODbL 1.0` / `simulated_demo` | OSM `amenity=shelter`/`emergency=assembly_point`, else candidate `school`/`community_centre`, else `data/demo/shelters.csv` | **AUTOMATIC / DEMO** | OSM + `data/demo/shelters.csv` |
| Demo UAV & Satellite Samples | DEMO MODE inference (`VisDrone`, `FloodNet`, `Sen1Floods11`/`Prithvi India chip`) | VisDrone `CC BY-NC-SA 3.0`; FloodNet `CC BY-SA 4.0` / `CC BY-NC-ND`; Sen1Floods11 `CC BY 4.0` | Downloaded in `scripts/fetch_data.py` into `data/demo/` | **AUTOMATIC** (`data/demo/`) | Hugging Face (`Voxel51/visdrone-mot`, `dronefreak/visdrone-yolo11s`, `takara-ai/FloodNet_2021-Track_2_Dataset_HF`, `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11`) |
| Response Resources, Depots, Capacities, Suitability Weights | Allocation, routing, shortages, what-if | `simulated_demo` / `DEMO ASSUMPTION` | Configured in `configs/config.yaml`, editable in UI | **MANUAL / CONFIG** (`simulated_demo`) | `configs/config.yaml` |
