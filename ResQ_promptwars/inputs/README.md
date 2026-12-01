# Field Inputs Folder (`inputs/`)

Drop optional real-mission files here before clicking **Run assessment** or running `python scripts/run_demo.py`:

- `video.mp4`: UAV mission video
- `telemetry.csv` (or DJI `.SRT`): columns `timestamp, lat, lon, alt_agl_m, yaw_deg, pitch_deg, roll_deg`
- `camera.yaml`: keys `fx, fy, cx, cy` (and optional distortion `k1, k2, p1, p2, k3`)
- `checkpoints.csv`: optional independent validation points with columns `id, frame, pixel_u, pixel_v, true_lat, true_lon`

If `video.mp4` or `telemetry.csv` is absent, ResQ runs **DEMO MODE** (real VisDrone YOLO inference on sample drone footage with synthetic Darbhanga flight telemetry stamped `simulated_demo`).
