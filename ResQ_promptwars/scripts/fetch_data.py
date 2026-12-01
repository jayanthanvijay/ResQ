#!/usr/bin/env python3
"""Fetch and cache AOI datasets, demo samples, and open-source model weights.

Logs every downloaded/cached artifact (URL, licence, byte size, SHA-256) into
docs/DATA_LOG.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import osmnx as ox
import planetary_computer
import rasterio
import requests
import yaml
from huggingface_hub import hf_hub_download
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import from_bounds as win_from_bounds

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "30")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")

ROOT = Path(__file__).resolve().parent.parent
DATA_LOG_PATH = ROOT / "docs" / "DATA_LOG.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_with_resume(url: str, dest: Path, timeout: int = 45, max_retries: int = 6) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        # Verify against Content-Length if available
        try:
            head = requests.head(url, allow_redirects=True, timeout=15)
            cl = head.headers.get("content-length")
            if cl and dest.stat().st_size == int(cl):
                return dest
        except Exception:
            return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
                if r.status_code == 416 and tmp.exists():
                    shutil.move(str(tmp), str(dest))
                    return dest
                r.raise_for_status()
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            f.write(chunk)
            shutil.move(str(tmp), str(dest))
            return dest
        except Exception as exc:
            print(f"  [retry {attempt}/{max_retries}] {url}: {exc}")
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def hf_fetch(
    repo_id: str,
    filename: str,
    dest: Path,
    repo_type: str = "model",
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
        )
    )
    shutil.copy2(cached, dest)
    return dest


def record_entry(
    entries: list[dict[str, Any]],
    category: str,
    path: Path,
    source_url: str,
    licence: str,
    notes: str = "",
) -> None:
    if not path.exists():
        return
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    entries.append(
        {
            "category": category,
            "path": str(rel),
            "url": source_url,
            "licence": licence,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "notes": notes,
        }
    )


def _fetch_stac_s2_window(
    item: dict[str, Any],
    bbox: list[float],
    bands: list[str],
    out_tif: Path,
) -> dict[str, Any]:
    signed = planetary_computer.sign(item)
    w, s, e, n = bbox
    with rasterio.open(signed["assets"][bands[0]]["href"]) as ref:
        tr = Transformer.from_crs("EPSG:4326", ref.crs, always_xy=True)
        x0, y0 = tr.transform(w, s)
        x1, y1 = tr.transform(e, n)
        minx, maxx = min(x0, x1), max(x0, x1)
        miny, maxy = min(y0, y1), max(y0, y1)
        # 10m grid for the AOI
        res = 10.0
        width = max(int(round((maxx - minx) / res)), 16)
        height = max(int(round((maxy - miny) / res)), 16)
        dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)
        dst_crs = ref.crs

    stack = np.zeros((len(bands), height, width), dtype=np.float32)
    for idx, b in enumerate(bands):
        href = signed["assets"][b]["href"]
        with rasterio.open(href) as src:
            resamp = Resampling.nearest if b == "SCL" else Resampling.bilinear
            reproject(
                source=rasterio.band(src, 1),
                destination=stack[idx],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=resamp,
            )

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(bands),
        dtype="float32",
        crs=dst_crs,
        transform=dst_transform,
        compress="deflate",
    ) as dst:
        dst.write(stack)
        dst.descriptions = tuple(bands)

    scl = stack[bands.index("SCL")]
    cloud_frac = float(((scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)).mean())
    water_frac = float((scl == 6).mean())
    return {
        "id": item["id"],
        "datetime": item["properties"]["datetime"],
        "tile_cloud_pct": item["properties"].get("eo:cloud_cover"),
        "aoi_cloud_pct": round(cloud_frac * 100.0, 2),
        "aoi_scl_water_pct": round(water_frac * 100.0, 2),
        "bands": bands,
        "shape": [len(bands), height, width],
        "crs": str(dst_crs),
    }


def _fetch_stac_s1_window(
    item: dict[str, Any],
    bbox: list[float],
    target_crs: Any,
    target_transform: Any,
    target_height: int,
    target_width: int,
    out_tif: Path,
) -> dict[str, Any]:
    signed = planetary_computer.sign(item)
    bands = ["vv", "vh"]
    stack = np.zeros((2, target_height, target_width), dtype=np.float32)
    for idx, b in enumerate(bands):
        href = signed["assets"][b]["href"]
        with rasterio.open(href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=stack[idx],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=target_transform,
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
            )
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=target_height,
        width=target_width,
        count=2,
        dtype="float32",
        crs=target_crs,
        transform=target_transform,
        compress="deflate",
    ) as dst:
        dst.write(stack)
        dst.descriptions = tuple(bands)
    return {
        "id": item["id"],
        "datetime": item["properties"]["datetime"],
        "bands": bands,
        "shape": [2, target_height, target_width],
    }


def fetch_aoi_data(cfg: dict[str, Any], entries: list[dict[str, Any]], with_s1: bool = False) -> None:
    cache_dir = ROOT / cfg["paths"]["cache_dir"]
    sat_dir = cache_dir / "sat"
    sat_dir.mkdir(parents=True, exist_ok=True)
    bbox = cfg["aoi"]["bbox"]
    w, s, e, n = bbox
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

    # 1. Sentinel-2 L2A pre & post
    s2_meta_path = sat_dir / "s2_metadata.json"
    s2_pre_tif = sat_dir / "s2_pre.tif"
    s2_post_tif = sat_dir / "s2_post.tif"
    s2_bands = ["B02", "B03", "B04", "B08", "B8A", "B11", "B12", "SCL"]

    if not (s2_pre_tif.exists() and s2_post_tif.exists() and s2_meta_path.exists()):
        print("[S2] Querying Planetary Computer STAC for pre/post Sentinel-2 L2A...")
        pre_dt = cfg["aoi"]["pre_event_dates"].split("/")
        post_dt = cfg["aoi"]["post_event_dates"].split("/")

        def find_item(dt_range: list[str], preferred_id: str) -> dict[str, Any]:
            r = requests.post(
                stac_url,
                json={
                    "collections": ["sentinel-2-l2a"],
                    "bbox": bbox,
                    "datetime": f"{dt_range[0]}T00:00:00Z/{dt_range[1]}T23:59:59Z",
                    "limit": 30,
                },
                timeout=20,
            )
            r.raise_for_status()
            feats = r.json().get("features", [])
            for f in feats:
                if f["id"] == preferred_id:
                    return f
            feats.sort(key=lambda x: x["properties"].get("eo:cloud_cover", 100.0))
            return feats[0]

        pre_item = find_item(pre_dt, cfg["aoi"]["preferred_pre_scene_id"])
        post_item = find_item(post_dt, cfg["aoi"]["preferred_post_scene_id"])
        print(f"  Pre S2:  {pre_item['id']}")
        print(f"  Post S2: {post_item['id']}")
        pre_info = _fetch_stac_s2_window(pre_item, bbox, s2_bands, s2_pre_tif)
        post_info = _fetch_stac_s2_window(post_item, bbox, s2_bands, s2_post_tif)
        s2_meta_path.write_text(
            json.dumps({"pre": pre_info, "post": post_info, "bbox": bbox}, indent=2),
            encoding="utf-8",
        )

    record_entry(entries, "AOI Satellite (S2 Pre)", s2_pre_tif, stac_url, "Copernicus Open Data")
    record_entry(entries, "AOI Satellite (S2 Post)", s2_post_tif, stac_url, "Copernicus Open Data")
    record_entry(entries, "AOI Satellite (S2 Meta)", s2_meta_path, stac_url, "Copernicus Open Data")

    # 2. Sentinel-1 RTC pre & post aligned to S2 grid (only when --with-s1 or already cached)
    s1_meta_path = sat_dir / "s1_metadata.json"
    s1_pre_tif = sat_dir / "s1_pre.tif"
    s1_post_tif = sat_dir / "s1_post.tif"
    if with_s1 and not (s1_pre_tif.exists() and s1_post_tif.exists() and s1_meta_path.exists()):
        print("[S1] Querying Planetary Computer STAC for pre/post Sentinel-1 RTC...")
        with rasterio.open(s2_post_tif) as ref:
            t_crs, t_tr, t_h, t_w = ref.crs, ref.transform, ref.height, ref.width

        def find_s1(dt_str: str) -> dict[str, Any]:
            dt0, dt1 = dt_str.split("/")
            r = requests.post(
                stac_url,
                json={
                    "collections": ["sentinel-1-rtc"],
                    "bbox": bbox,
                    "datetime": f"{dt0}T00:00:00Z/{dt1}T23:59:59Z",
                    "limit": 20,
                },
                timeout=20,
            )
            r.raise_for_status()
            feats = r.json().get("features", [])
            feats.sort(key=lambda x: x["properties"]["datetime"], reverse=True)
            return feats[0]

        s1_pre_item = find_s1(cfg["aoi"]["pre_event_dates"])
        s1_post_item = find_s1(cfg["aoi"]["post_event_dates"])
        print(f"  Pre S1:  {s1_pre_item['id']}")
        print(f"  Post S1: {s1_post_item['id']}")
        pre1 = _fetch_stac_s1_window(s1_pre_item, bbox, t_crs, t_tr, t_h, t_w, s1_pre_tif)
        post1 = _fetch_stac_s1_window(s1_post_item, bbox, t_crs, t_tr, t_h, t_w, s1_post_tif)
        s1_meta_path.write_text(json.dumps({"pre": pre1, "post": post1}, indent=2), encoding="utf-8")

    record_entry(entries, "AOI Satellite (S1 Pre)", s1_pre_tif, stac_url, "Copernicus Open Data")
    record_entry(entries, "AOI Satellite (S1 Post)", s1_post_tif, stac_url, "Copernicus Open Data")

    # 3. WorldPop 100 m India COG windowed read
    wp_tif = cache_dir / "worldpop_aoi.tif"
    wp_url = "https://data.source.coop/wfp/wp-pop-icunadj/ind/ind_ppp_2020_UNadj_constrained.tif"
    wp_fallback = "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/IND/ind_ppp_2020_constrained.tif"
    used_wp_url = wp_url
    if not wp_tif.exists():
        print("[WorldPop] Window-reading 100 m India constrained COG...")
        for candidate in [wp_url, wp_fallback]:
            try:
                with rasterio.open(candidate) as src:
                    win = win_from_bounds(w, s, e, n, src.transform)
                    arr = src.read(1, window=win)
                    tr = src.window_transform(win)
                    profile = src.profile.copy()
                    profile.update(
                        driver="GTiff",
                        height=arr.shape[0],
                        width=arr.shape[1],
                        transform=tr,
                        compress="deflate",
                    )
                    with rasterio.open(wp_tif, "w", **profile) as dst:
                        dst.write(arr, 1)
                used_wp_url = candidate
                break
            except Exception as exc:
                print(f"  WorldPop failed on {candidate}: {exc}")
    record_entry(entries, "AOI Population (WorldPop)", wp_tif, used_wp_url, "CC BY 4.0")

    # 4. Open-Meteo rainfall (archive around event_date + forecast)
    rain_json = cache_dir / "rainfall.json"
    archive_url = "https://archive-api.open-meteo.com/v1/archive"
    forecast_url = "https://api.open-meteo.com/v1/forecast"
    if not rain_json.exists():
        print("[Rainfall] Fetching Open-Meteo historical + forecast rainfall...")
        lat_c = round((s + n) / 2.0, 4)
        lon_c = round((w + e) / 2.0, 4)
        ev = cfg["aoi"]["event_date"]
        start_arch = (datetime.fromisoformat(ev).replace(tzinfo=timezone.utc)).strftime("%Y-%m-%d")
        # 5 days prior up to event_date
        from datetime import timedelta

        ev_dt = datetime.fromisoformat(ev)
        arch_start = (ev_dt - timedelta(days=5)).strftime("%Y-%m-%d")
        arch_resp = requests.get(
            archive_url,
            params={
                "latitude": lat_c,
                "longitude": lon_c,
                "start_date": arch_start,
                "end_date": ev,
                "hourly": "precipitation,rain",
                "timezone": "Asia/Kolkata",
            },
            timeout=20,
        )
        arch_resp.raise_for_status()
        fc_resp = requests.get(
            forecast_url,
            params={
                "latitude": lat_c,
                "longitude": lon_c,
                "hourly": "precipitation,rain",
                "forecast_days": 3,
                "timezone": "Asia/Kolkata",
            },
            timeout=20,
        )
        fc_resp.raise_for_status()
        rain_json.write_text(
            json.dumps(
                {
                    "centroid": {"lat": lat_c, "lon": lon_c},
                    "event_date": ev,
                    "archive": arch_resp.json(),
                    "forecast": fc_resp.json(),
                    "attribution": "Weather data by Open-Meteo.com",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    record_entry(entries, "AOI Rainfall (Open-Meteo)", rain_json, archive_url, "CC BY 4.0 (Non-Commercial)")

    # 5. OSMnx roads, bridges, hospitals, shelters, buildings (with mirror fallback)
    endpoints = cfg["spatial"]["overpass_endpoints"]
    ox.settings.requests_timeout = 120
    ox.settings.timeout = 120
    ox.settings.http_user_agent = "ResQ-Disaster-Assessment/0.1 (hackathon-research)"
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir / "osmnx_http")

    def run_overpass(fn):
        last_err = None
        for attempt in range(2):
            for ep in endpoints:
                ox.settings.overpass_url = ep
                try:
                    return fn()
                except Exception as exc:
                    print(f"  Overpass {ep} (try {attempt+1}) failed: {exc}")
                    last_err = exc
                    time.sleep(3)
        raise last_err  # type: ignore[misc]

    roads_path = cache_dir / "osm_roads.graphml"
    if not roads_path.exists():
        print("[OSM] Fetching drivable road network...")
        try:
            ox.settings.overpass_url = "https://overpass-api.de/api/interpreter"
            # Check cache first via default overpass-api.de URL hash match, then fallback mirrors
            G = ox.graph_from_bbox((w, s, e, n), network_type="drive")
        except Exception:
            G = run_overpass(lambda: ox.graph_from_bbox((w, s, e, n), network_type="drive"))
        ox.save_graphml(G, roads_path)
    record_entry(entries, "AOI OSM Road Graph", roads_path, endpoints[0], "ODbL 1.0")

    feature_specs = [
        ("osm_buildings.gpkg", {"building": True}, "AOI OSM Buildings"),
        ("osm_hospitals.gpkg", {"amenity": ["hospital", "clinic", "doctors"]}, "AOI OSM Hospitals"),
        ("osm_shelters.gpkg", {"amenity": ["shelter", "school", "community_centre"], "emergency": ["assembly_point"]}, "AOI OSM Shelters/Candidates"),
        ("osm_bridges.gpkg", {"bridge": True}, "AOI OSM Bridges"),
    ]
    for fname, tags, cat in feature_specs:
        out_p = cache_dir / fname
        if not out_p.exists():
            print(f"[OSM] Fetching {fname}...")
            try:
                gdf = run_overpass(lambda t=tags: ox.features_from_bbox((w, s, e, n), tags=t))
                # Clean list/dict columns for GPKG compatibility
                for col in gdf.columns:
                    if col != "geometry" and gdf[col].dtype == object:
                        gdf[col] = gdf[col].astype(str)
                gdf.to_file(out_p, driver="GPKG")
            except Exception as exc:
                print(f"  [WARN] {fname} failed ({exc}); writing empty GeoPackage")
                import geopandas as gpd

                gpd.GeoDataFrame(geometry=[], crs="EPSG:4326").to_file(out_p, driver="GPKG")
        record_entry(entries, cat, out_p, endpoints[0], "ODbL 1.0")


def fetch_demo_samples(cfg: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    demo_dir = ROOT / cfg["paths"]["demo_dir"]

    # 1. Prithvi India S2 chip + inference code
    sat_demo = demo_dir / "sat"
    for fname in ["examples/India_900498_S2Hand.tif", "config.yaml", "inference.py"]:
        dest = sat_demo / Path(fname).name
        hf_fetch("ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11", fname, dest)
        record_entry(
            entries,
            "Demo Sat Chip (Prithvi India)",
            dest,
            f"https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11/blob/main/{fname}",
            "Apache-2.0 / Sen1Floods11 CC BY 4.0",
        )

    # 2. FloodNet sample UAV images
    fn_demo = demo_dir / "floodnet"
    sample_url = "https://raw.githubusercontent.com/BinaLab/FloodNet-Supervised_v1.0/main/FloodNet-Sample.jpg"
    p_sample = download_with_resume(sample_url, fn_demo / "FloodNet-Sample.jpg")
    record_entry(entries, "Demo UAV FloodNet Sample", p_sample, sample_url, "FloodNet CC BY-NC-ND")

    for img_name in ["10163.JPG", "10164.JPG", "10167.JPG", "10174.JPG"]:
        dest = fn_demo / img_name
        hf_fetch(
            "takara-ai/FloodNet_2021-Track_2_Dataset_HF",
            f"test_image/img/{img_name}",
            dest,
            repo_type="dataset",
        )
        record_entry(
            entries,
            "Demo UAV FloodNet Test Frame",
            dest,
            f"https://huggingface.co/datasets/takara-ai/FloodNet_2021-Track_2_Dataset_HF/blob/main/test_image/img/{img_name}",
            "CC BY-SA 4.0 / FloodNet CC BY-NC-ND",
        )

    # 3. VisDrone sequential UAV frames (contiguous sequence: 0000001.jpg .. 0000025.jpg)
    vd_demo = demo_dir / "visdrone"
    seq_files = [f"data/{i:07d}.jpg" for i in range(1, 26)]
    for sf in seq_files:
        dest = vd_demo / Path(sf).name
        try:
            hf_fetch("Voxel51/visdrone-mot", sf, dest, repo_type="dataset")
            record_entry(
                entries,
                "Demo UAV VisDrone-MOT Frame",
                dest,
                f"https://huggingface.co/datasets/Voxel51/visdrone-mot/blob/main/{sf}",
                "VisDrone Academic / CC BY-NC-SA 3.0",
            )
        except Exception as exc:
            print(f"  [WARN] VisDrone frame {sf} skipped: {exc}")

    # Stitch contiguous VisDrone frames into visdrone_demo.mp4
    import cv2

    demo_mp4 = vd_demo / "visdrone_demo.mp4"
    if not demo_mp4.exists():
        imgs = [cv2.imread(str(vd_demo / Path(sf).name)) for sf in seq_files]
        imgs = [im for im in imgs if im is not None]
        if imgs:
            h, w, _ = imgs[0].shape
            vw = None
            for codec in ("avc1", "mp4v"):
                cand = cv2.VideoWriter(str(demo_mp4), cv2.VideoWriter_fourcc(*codec), 5.0, (w, h))
                if cand.isOpened():
                    vw = cand
                    break
                cand.release()
            if vw is not None:
                for _ in range(2):
                    for im in imgs:
                        if im.shape[:2] != (h, w):
                            im = cv2.resize(im, (w, h))
                        vw.write(im)
                vw.release()
    record_entry(entries, "Demo UAV VisDrone Clip", demo_mp4, "Local stitch of Voxel51/visdrone-mot frames", "VisDrone Academic / CC BY-NC-SA 3.0")


def fetch_models(
    cfg: dict[str, Any],
    entries: list[dict[str, Any]],
    with_prithvi: bool = False,
    with_all_uav: bool = False,
    with_tf_weights: bool = False,
    with_beacongis: bool = False,
    with_ml4floods: bool = False,
    with_rescuenet: bool = False,
) -> None:
    models_dir = ROOT / cfg["paths"]["cache_dir"] / "models"

    # A. UAV detectors (small variant primary + optional extras)
    uav_repos = ["dronefreak/visdrone-yolo11s"]
    if with_all_uav:
        uav_repos.extend(["dronefreak/visdrone-yolo26s", "dronefreak/visdrone-yolo11m", "dronefreak/visdrone-yolo26m"])
    for repo in uav_repos:
        short = repo.split("/")[1]
        for fname in ["best.pt", "args.yaml"]:
            dest = models_dir / short / fname
            hf_fetch(repo, fname, dest)
            record_entry(entries, f"Model UAV ({short})", dest, f"https://huggingface.co/{repo}/blob/main/{fname}", "AGPL-3.0")

    if with_all_uav:
        dest_betty = models_dir / "betty0_uav_traffic" / "yolo26s_visdrone_640.onnx"
        hf_fetch("betty0/uav-traffic-vision", "yolo26s_visdrone_640.onnx", dest_betty)
        record_entry(
            entries,
            "Model UAV Fallback (ONNX)",
            dest_betty,
            "https://huggingface.co/betty0/uav-traffic-vision/blob/main/yolo26s_visdrone_640.onnx",
            "visdrone-academic-only",
        )

    # C. UAV building damage (RescueNet YOLOv10s)
    if with_rescuenet:
        dest_dmg = models_dir / "rescuenet_yolov10" / "best.pt"
        hf_fetch("dolphinium/rescuenet-damaged-building-detection", "weights/best.pt", dest_dmg, repo_type="space")
        record_entry(
            entries,
            "Model UAV Building Damage",
            dest_dmg,
            "https://huggingface.co/spaces/dolphinium/rescuenet-damaged-building-detection/blob/main/weights/best.pt",
            "Apache-2.0 / MIT (RescueNet CC BY-NC-ND)",
        )

    # D. ml4floods (31 MB)
    if with_ml4floods:
        for fname in ["models/WF2_unetv2_bgriswirs/model.pt", "models/WF2_unetv2_bgriswirs/config.json"]:
            dest = models_dir / "ml4floods" / Path(fname).name
            hf_fetch("isp-uv-es/ml4floods", fname, dest)
            record_entry(
                entries,
                "Model Sat Flood (ml4floods)",
                dest,
                f"https://huggingface.co/isp-uv-es/ml4floods/blob/main/{fname}",
                "CC BY-NC 4.0",
            )

    # D. Prithvi 300M (1.28 GB, 30-min timebox)
    if with_prithvi:
        dest_p = models_dir / "prithvi" / "Prithvi-EO-V2-300M-TL-Sen1Floods11.pt"
        hf_fetch("ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11", "Prithvi-EO-V2-300M-TL-Sen1Floods11.pt", dest_p)
        record_entry(
            entries,
            "Model Sat Flood (Prithvi 300M)",
            dest_p,
            "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11/blob/main/Prithvi-EO-V2-300M-TL-Sen1Floods11.pt",
            "Apache-2.0",
        )

    # E. beaconGIS xBD ONNX
    if with_beacongis:
        rel_base = "https://github.com/azeldev/beaconGIS/releases/download/v1.0.0"
        for asset in ["loc_best_fp16.onnx", "cls_best_fp16.onnx"]:
            dest = models_dir / "beacongis" / asset
            download_with_resume(f"{rel_base}/{asset}", dest, timeout=60)
            record_entry(
                entries,
                "Model Sat Damage (beaconGIS ONNX)",
                dest,
                f"{rel_base}/{asset}",
                "CC BY-NC-SA 4.0",
            )

    # B. Doodleverse Seg2Map Res-UNet (Zenodo 7566797)
    if with_tf_weights:
        z_base = "https://zenodo.org/api/records/7566797/files"
        for zf in ["floodnet_resunet_v7_fullmodel.h5", "floodnet_resunet_v7.json", "classes.txt"]:
            dest = models_dir / "floodnet_resunet" / zf
            download_with_resume(f"{z_base}/{zf}/content", dest, timeout=60)
            record_entry(
                entries,
                "Model UAV Flood Seg (Zenodo 7566797)",
                dest,
                f"{z_base}/{zf}/content",
                "CC BY 4.0 (FloodNet CC BY-NC-ND)",
            )


def write_data_log(entries: list[dict[str, Any]]) -> None:
    DATA_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# ResQ Data & Model Download Log",
        "",
        f"Last updated: {now}",
        "",
        "| Category | Local Path | Licence | Size (bytes) | SHA-256 | Source URL |",
        "|---|---|---|---:|---|---|",
    ]
    seen: set[str] = set()
    for e in entries:
        if e["path"] in seen:
            continue
        seen.add(e["path"])
        lines.append(
            f"| {e['category']} | `{e['path']}` | {e['licence']} | {e['size_bytes']} | `{e['sha256']}` | {e['url']} |"
        )
    DATA_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ResQ AOI data, demo samples, and model weights.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--skip-aoi", action="store_true")
    parser.add_argument("--skip-demo", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--with-s1", action="store_true", help="Also fetch Sentinel-1 RTC pre/post COGs")
    parser.add_argument("--with-prithvi", action="store_true", help="Also fetch 1.28 GB Prithvi checkpoint")
    parser.add_argument("--with-all-uav", action="store_true", help="Also fetch medium YOLO variants + betty0 ONNX")
    parser.add_argument("--with-tf-weights", action="store_true", help="Also fetch Zenodo 7566797 TF weights")
    parser.add_argument("--with-beacongis", action="store_true", help="Also fetch beaconGIS xBD ONNX weights")
    parser.add_argument("--with-ml4floods", action="store_true", help="Also fetch ml4floods weights")
    parser.add_argument("--with-rescuenet", action="store_true", help="Also fetch RescueNet YOLOv10 weights")
    args = parser.parse_args()

    cfg = load_config(args.config)
    entries: list[dict[str, Any]] = []

    if not args.skip_aoi:
        fetch_aoi_data(cfg, entries, with_s1=args.with_s1)
    if not args.skip_demo:
        fetch_demo_samples(cfg, entries)
    if not args.skip_models:
        fetch_models(
            cfg,
            entries,
            with_prithvi=args.with_prithvi,
            with_all_uav=args.with_all_uav,
            with_tf_weights=args.with_tf_weights,
            with_beacongis=args.with_beacongis,
            with_ml4floods=args.with_ml4floods,
            with_rescuenet=args.with_rescuenet,
        )
    write_data_log(entries)
    print(f"Done. Logged {len(entries)} artifacts to {DATA_LOG_PATH}")


if __name__ == "__main__":
    main()
