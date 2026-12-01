#!/usr/bin/env python3
"""Measure actual UAV detector inference latency/FPS/memory across CPU, MPS, and ONNX (strides 1/2/5)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import psutil
import torch

from resq.config import PROJECT_ROOT, load_config, resolve_path

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "data" / "cache" / "ultralytics"))


def bench_video(model, video_path: Path, device: str, stride: int, label: str) -> dict[str, object]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(fr)
        idx += 1
    cap.release()
    if not frames:
        return {}

    # Warmup
    model.predict(frames[0], imgsz=640, device=device, verbose=False)
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    for fr in frames:
        model.predict(fr, imgsz=640, conf=0.25, device=device, verbose=False)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    rss_after = proc.memory_info().rss / (1024 * 1024)
    fps = len(frames) / elapsed
    ms_per_frame = (elapsed / len(frames)) * 1000.0
    return {
        "model": label,
        "device": device,
        "stride": stride,
        "frames": len(frames),
        "elapsed_s": round(elapsed, 3),
        "ms_per_frame": round(ms_per_frame, 2),
        "fps": round(fps, 2),
        "rss_mb": round(max(rss_before, rss_after), 1),
    }


def main() -> None:
    from ultralytics import YOLO

    cfg = load_config()
    video_path = resolve_path(cfg["paths"]["demo_dir"]) / "visdrone" / "visdrone_demo.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Demo video missing: {video_path}")

    models_dir = resolve_path(cfg["paths"]["cache_dir"]) / "models"
    pt_path = models_dir / "visdrone-yolo11s" / "best.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"VisDrone weights missing: {pt_path}")

    rows = []
    pt_model = YOLO(str(pt_path))
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        for stride in (1, 2, 5):
            rows.append(bench_video(pt_model, video_path, dev, stride, "visdrone-yolo11s.pt"))

    onnx_path = models_dir / "visdrone-yolo11s" / "best.onnx"
    if not onnx_path.exists():
        exported = pt_model.export(format="onnx", imgsz=640, simplify=False)
        exported_p = Path(str(exported))
        if exported_p.exists() and exported_p != onnx_path:
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            exported_p.replace(onnx_path)
    if onnx_path.exists():
        onnx_model = YOLO(str(onnx_path), task="detect")
        for stride in (1, 2, 5):
            rows.append(bench_video(onnx_model, video_path, "cpu", stride, "visdrone-yolo11s.onnx"))

    lines = [
        "# ResQ Edge & Inference Benchmarks",
        "",
        "Measured on Apple M4 (macOS 26.5.1, 16 GB RAM). Export validated on Apple M4 CPU/MPS/ONNX; **not tested on NVIDIA Jetson**.",
        "",
        "| Model | Device | Frame Stride | Frames | Elapsed (s) | Latency (ms/frame) | Throughput (FPS) | Process RSS (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if not r:
            continue
        lines.append(
            f"| {r['model']} | {r['device']} | {r['stride']} | {r['frames']} | {r['elapsed_s']} | {r['ms_per_frame']} | {r['fps']} | {r['rss_mb']} |"
        )
    out = PROJECT_ROOT / "docs" / "BENCHMARKS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
