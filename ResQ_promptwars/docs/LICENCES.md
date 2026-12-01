# ResQ Licences & Usage Constraints

This document summarizes the verified licensing terms for all models, frameworks, and datasets used in ResQ. ResQ is built as an **academic/hackathon humanitarian decision-support prototype**; commercial deployment requires replacing non-commercial/copyleft assets or obtaining appropriate commercial licences.

## 1. Non-Commercial / Research-Only Constraints
- **VisDrone Dataset & Derived Weights** (`Voxel51/VisDrone2019-DET`, `betty0/uav-traffic-vision`, `dronefreak/visdrone-*` training data): VisDrone2019-DET is released under **CC BY-NC-SA 3.0** / `visdrone-academic-only`. Derived weights are restricted to **academic/research, non-commercial use**.
- **FloodNet Dataset** (`BinaLab/FloodNet-Supervised_v1.0`, `takara-ai/FloodNet_2021-Track_2_Dataset_HF` vs Zenodo `7566797`): Official FloodNet dataset is **CC BY-NC-ND** (note: Doodleverse Zenodo `7566797` model release carries `CC BY 4.0` metadata, while the underlying FloodNet data is non-commercial).
- **RescueNet Dataset** (`dolphinium/rescuenet-damaged-building-detection`): Model weights in `dolphinium/damaged-building-detection` are tagged **MIT** and the HF Space **Apache-2.0**, while the underlying RescueNet imagery dataset is **CC BY-NC-ND** (non-commercial, no derivatives of raw data).
- **ml4floods Pretrained Weights** (`isp-uv-es/ml4floods`): Pretrained models and WorldFloods data are **CC BY-NC 4.0** (non-commercial only). The `ml4floods` codebase is **LGPL-3.0**.
- **beaconGIS xBD Model Weights** (`azeldev/beaconGIS` release `v1.0.0`): Weights are **CC BY-NC-SA 4.0** (inherited from xView2/xBD dataset: academic, research, humanitarian, educational use only; derivatives must share-alike under CC BY-NC-SA 4.0).
- **Open-Meteo Public API**: Weather data is **CC BY 4.0** with mandatory attribution (*"Weather data by Open-Meteo.com"*). Free public API is **non-commercial only** (commercial use requires a paid API key or self-hosting their **AGPL-3.0** server).

## 2. Copyleft / Share-Alike Software Licences
- **Ultralytics YOLO (`ultralytics==8.4.224`) & `dronefreak/visdrone-*` weights**: **AGPL-3.0**. Any network service or distributed derivative incorporating Ultralytics code/AGPL weights must disclose source code under AGPL-3.0 or obtain an Ultralytics enterprise licence.
- **beaconGIS Plugin Source Code**: **GPL-2.0+**. ResQ does **not** copy or import GPL plugin code from `beaconGIS`; ResQ writes its own clean ONNX Runtime inference module against the published `.onnx` weights.
- **OpenStreetMap Data (`osmnx` / Overpass)**: **ODbL 1.0** (Open Database License). Mandatory attribution: *"© OpenStreetMap contributors"*.

## 3. Permissive Licences
- **Prithvi-EO-2.0-300M-TL-Sen1Floods11** (`ibm-nasa-geospatial`): **Apache-2.0**; **Sen1Floods11** benchmark dataset: **CC BY 4.0**.
- **WorldPop 100 m Constrained Population** (`wfp/wp-pop-icunadj` / WorldPop): **CC BY 4.0** (attribution required).
- **Sentinel-2 L2A & Sentinel-1 RTC (Copernicus / ESA via Microsoft Planetary Computer)**: Copernicus Free, Full, and Open Data Policy; Planetary Computer Python tooling **MIT**.
- **GeoAI WHU Building Model** (`giswqs/whu-building-unetplusplus-efficientnet-b4`, off by default): **Apache-2.0**.
- **Core Python Geospatial & Web Stack** (`numpy`, `pandas`, `geopandas`, `shapely`, `rasterio`, `pyproj`, `scipy`, `networkx`, `streamlit`, `pydantic`, `onnxruntime`, `fpdf2`): BSD / MIT / Apache-2.0 permissive licences (note `osmnx` is MIT; `folium` is MIT).
