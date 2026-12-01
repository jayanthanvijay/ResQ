# ResQ Georeferencing Model & Conventions

## Ray-Plane Projection (`src/resq/geo/georef.py`)
1. Pixel `(u, v)` is undistorted using intrinsics `K` and distortion `[k1, k2, p1, p2, k3]` into normalized camera ray `d_cam = [x_n, y_n, 1]^T` (`+X_cam` right, `+Y_cam` down, `+Z_cam` optical axis).
2. Default angle conventions (configurable in `configs/config.yaml`):
   - `yaw_clockwise_from_north: true` (`0 deg` = North, `90 deg` = East).
   - `gimbal_pitch_nadir_deg: -90.0` (`-90 deg` = straight down nadir, `0 deg` = horizon forward).
   - `roll_deg`: clockwise roll around `+Z_cam`.
3. Camera-to-ENU rotation `R_cam_to_enu = R_yaw(-psi) @ R_pitch(theta) @ M_base @ R_roll(phi)` rotates `d_cam` into `d_enu = (d_E, d_N, d_U)`.
4. Flat-ground intersection at camera altitude `alt_agl_m = h`: `t = -h / d_U` (requires `d_U < -1e-4`), `offset_EN = (t * d_E, t * d_N)`.
5. Camera WGS84 `(lat, lon)` is transformed to local UTM via `pyproj`, offset by `offset_EN`, and converted back to WGS84.

## Telemetry Ingestion Priority
1. `inputs/telemetry.csv` (`timestamp, lat, lon, alt_agl_m, yaw_deg, pitch_deg, roll_deg`)
2. DJI-style `inputs/*.srt` sidecar
3. DEMO MODE synthetic linear flight path over Darbhanga AOI (stamped `georef_status="simulated_demo"` and `provenance="simulated_demo"`)

## Known Error Sources
- GNSS horizontal uncertainty (~1–3 m), barometric/AGL altitude drift (~1–2 m), yaw & gimbal pitch/roll bias (amplified strongly with oblique tilt), flat-terrain assumption (no DEM relief correction), lens distortion, and video/telemetry clock sync (`clock_offset_sec` configurable).
