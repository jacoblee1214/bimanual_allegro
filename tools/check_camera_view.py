#!/usr/bin/env python3
"""
check_camera_view.py — is the ego camera where it should be? Two seconds of frames, no robot.

Prints the camera's tilt (IMU), how many hands the detector finds per frame, the hands'
distance (depth at the middle knuckle) and where they are in the picture, and writes the last
frame with the landmarks drawn. Target (docs/13_wrist_rotation.md, clip ego_turns2): both hands
found, 0.3 to 0.5 m away, near the picture's middle, the operator's head not in the picture.

Usage (with .venv-vision):
    tools/check_camera_view.py [--out data/runs/camera_view.jpg]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vision.hand_tracker import HandTracker  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO / "data" / "runs" / "camera_view.jpg")
    args = p.parse_args()
    from vision import camera_roles

    pipe, cfg = rs.pipeline(), rs.config()
    camera_roles.use(cfg)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.accel)
    pipe.start(cfg)
    align, tracker = rs.align(rs.stream.color), HandTracker(gpu=True)
    accel, count, distance, where, picture = [], [], [], [], None
    try:
        for i in range(75):
            frames = pipe.wait_for_frames()
            a = frames.first_or_default(rs.stream.accel)
            if a:
                m = a.as_motion_frame().get_motion_data()
                accel.append([m.x, m.y, m.z])
            frames = align.process(frames)
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d or i < 15:
                continue
            picture = np.asanyarray(c.get_data()).copy()
            depth = np.asanyarray(d.get_data()) * 0.001
            hands = tracker.detect(picture, i / 30.0)
            count.append(len(hands))
            for h in hands:
                x, y = h.image_landmarks[9, :2]
                u, v = int(x * 640), int(y * 480)
                where.append((x, y))
                if 0 <= u < 640 and 0 <= v < 480 and depth[v, u] > 0:
                    distance.append(depth[v, u])
                for q in (h.image_landmarks[:, :2] * (640, 480)).astype(int):
                    cv2.circle(picture, tuple(int(k) for k in q), 3, (0, 255, 0), -1)
    finally:
        pipe.stop()
    up = np.mean(accel, 0)
    up /= np.linalg.norm(up)
    print(f"tilt: {np.degrees(np.arcsin(-up[2])):.1f} deg down")
    print("hands per frame, 0/1/2: " + "/".join(str(count.count(k)) for k in (0, 1, 2)) + f" of {len(count)} frames")
    if distance:
        print(f"hand distance: p50 {np.median(distance):.2f} m (min {min(distance):.2f}, max {max(distance):.2f})")
    if where:
        w = np.array(where)
        print(f"hands in the picture: x {w[:, 0].min():.2f} to {w[:, 0].max():.2f}, y {w[:, 1].min():.2f} to {w[:, 1].max():.2f} (0 left/top, 1 right/bottom)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), picture)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
