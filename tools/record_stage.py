#!/usr/bin/env python3
"""
record_stage.py — film the robot with the stage camera (vision/camera_roles.py) while a run goes on.

Writes <out>/stage.mp4 and one still per second, <out>/stage/<seconds>.jpg, until it is stopped
(SIGINT or SIGTERM). Does nothing if no stage camera is set. tools/run_teleop_real_v2.sh starts it.

Usage (with .venv-vision):
    tools/record_stage.py --out data/runs/t1
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import camera_roles  # noqa: E402

FPS = 15


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not camera_roles.cameras().get("stage"):
        return
    running = [True]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: running.__setitem__(0, False))
    (args.out / "stage").mkdir(parents=True, exist_ok=True)
    pipe, cfg = rs.pipeline(), rs.config()
    camera_roles.use(cfg, "stage")
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, FPS)
    pipe.start(cfg)
    video = cv2.VideoWriter(str(args.out / "stage.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    start, stills = time.time(), 0
    try:
        while running[0]:
            image = np.asanyarray(pipe.wait_for_frames(3000).get_color_frame().get_data())
            video.write(image)
            t = time.time() - start
            if t >= stills:
                cv2.imwrite(str(args.out / "stage" / f"{stills:04d}.jpg"), image)
                stills += 1
    finally:
        video.release()
        pipe.stop()


if __name__ == "__main__":
    main()
