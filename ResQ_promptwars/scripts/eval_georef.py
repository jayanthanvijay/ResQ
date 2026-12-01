#!/usr/bin/env python3
"""Run georeferencing error evaluation (Monte Carlo simulation + optional checkpoints.csv)."""

from __future__ import annotations

import json
from pathlib import Path

from resq.config import load_config, resolve_path
from resq.geo.eval_georef import evaluate_checkpoints, run_georef_simulation
from resq.geo.georef import load_camera_intrinsics, resolve_frame_poses


def main() -> None:
    cfg = load_config()
    sim = run_georef_simulation(cfg)
    print("=== Georeferencing Simulation ===")
    print(sim.model_dump_json(indent=2))

    ckpt_csv = resolve_path(cfg["paths"]["inputs_dir"]) / "checkpoints.csv"
    if ckpt_csv.exists():
        poses, _, _ = resolve_frame_poses(
            resolve_path(cfg["paths"]["inputs_dir"]),
            [(i, i * 0.2) for i in range(100)],
            load_camera_intrinsics(resolve_path(cfg["paths"]["inputs_dir"]), cfg, 1280, 720),
            1280,
            720,
            cfg,
        )
        real = evaluate_checkpoints(ckpt_csv, poses, load_camera_intrinsics(resolve_path(cfg["paths"]["inputs_dir"]), cfg, 1280, 720), cfg)
        if real:
            print("=== Field Checkpoints Evaluation ===")
            print(real.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
