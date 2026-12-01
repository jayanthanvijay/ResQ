# ResQ Models Documentation

This document records the exact models configured, fallback chains, licences, and runtime status observed on this system.

| Component | Primary Model | Fallback 1 | Fallback 2 | Licence Summary | Runtime Status |
|---|---|---|---|---|---|
| **UAV Object Detection** (`Detector`) | `dronefreak/visdrone-yolo11s` (`best.pt`, VisDrone 10 classes) | `betty0/uav-traffic-vision` (`yolo26s_visdrone_640.onnx`, optional) | Ultralytics `yolo11n.pt` (COCO person/car/bus/truck) | Ultralytics: `AGPL-3.0`; VisDrone data: `CC BY-NC-SA 3.0` / academic-only | Verified; fetching `visdrone-yolo11s` |
| **Multi-Object Tracking** | Ultralytics ByteTrack (`bytetrack.yaml`) | Per-frame box IDs | — | `AGPL-3.0` / `MIT` | Installed (`ultralytics 8.4.224`) |
| **Satellite Flood Extent** (`FloodSource`) | `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11` (`terratorch`) | Classical Sentinel-2 NDWI (`(B03 - B08)/(B03 + B08)` — labelled `"classical, not ML"`) | Bundled `simulated_demo` flood polygon | Prithvi: `Apache-2.0`; Sen1Floods11: `CC BY 4.0` | `terratorch` installed; Prithvi 1.28 GB weight download subject to 30-min timebox |
| **Buildings / Roads / Facilities** | OpenStreetMap via `osmnx` (cached) | Empty fallback + `data/demo/shelters.csv` (`simulated_demo`) | — | `ODbL 1.0` (`© OpenStreetMap contributors`) | Verified on Darbhanga AOI |
| **Population Exposure** | WorldPop 100 m Constrained India COG | `data.worldpop.org` mirror | — | `CC BY 4.0` | Verified windowed read (`~439k` in AOI) |

> **Caveats:**
> - UAV people/pedestrian recall is typically lower than vehicle recall at high drone altitudes; vehicle detections are more reliable.
> - Classical NDWI is explicitly labelled `"classical, not ML"` in outputs and UI whenever used.
> - Upstream self-reported dataset benchmarks are not claimed as accuracy on Darbhanga AOI or demo video.
