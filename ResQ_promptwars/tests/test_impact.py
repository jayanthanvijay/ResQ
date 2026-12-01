"""Unit tests for UTM area/length, toy raster zonal sum, and road graph blockage."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box

from resq.geo.impact import area_weighted_zonal_sum


def test_area_weighted_zonal_sum_on_toy_raster(tmp_path: Path) -> None:
    # 2x2 raster covering lon [0, 2], lat [0, 2], each pixel = 100 people (total = 400)
    tif = tmp_path / "toy_pop.tif"
    arr = np.full((2, 2), 100.0, dtype=np.float32)
    transform = from_bounds(0.0, 0.0, 2.0, 2.0, 2, 2)
    with rasterio.open(
        tif, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32", crs="EPSG:4326", transform=transform
    ) as dst:
        dst.write(arr, 1)

    # Full raster -> 400
    full_poly = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 2.0, 2.0)], crs="EPSG:4326")
    assert math.isclose(area_weighted_zonal_sum(tif, full_poly), 400.0, rel_tol=1e-4)

    # Half of top-left pixel ([0, 1.5] x [0.5, 2.0] covers 1/4 of whole raster = 100? Let's check: [0, 0.5] x [1.0, 2.0] = 0.5 of pixel (0,0) = 50)
    half_cell = gpd.GeoDataFrame(geometry=[box(0.0, 1.0, 0.5, 2.0)], crs="EPSG:4326")
    assert math.isclose(area_weighted_zonal_sum(tif, half_cell), 50.0, rel_tol=1e-4)


def test_utm_area_known_polygon() -> None:
    # ~1 km x 1 km polygon near Darbhanga in UTM 45N (EPSG:32645) -> converted to WGS84 -> estimate_utm_crs
    utm_sq = gpd.GeoDataFrame(geometry=[box(385000, 2888000, 386000, 2889000)], crs="EPSG:32645")
    wgs_sq = utm_sq.to_crs("EPSG:4326")
    utm_est = wgs_sq.estimate_utm_crs()
    area_m2 = float(wgs_sq.to_crs(utm_est).geometry.area.iloc[0])
    assert abs(area_m2 - 1_000_000.0) < 100.0
