#!/usr/bin/env python3
"""
setup_cameras.py — say which RealSense looks at the hands and which at the robot.

Without arguments: lists the cameras and saves one picture of each to data/runs/cam_<model>.jpg.
With --hand: writes config/cameras.local.yaml (vision/camera_roles.py), which the tracker, the
tilt measurement, the recorders and the run script then follow.

Usage (with .venv-vision):
    tools/setup_cameras.py                                  # look
    tools/setup_cameras.py --hand D455 --stage D456         # by model, or by the end of the serial
    tools/setup_cameras.py --hand D455 --stage D456 --yaw 180
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vision import camera_roles  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hand", help="model (D455) or end of the serial of the camera on the hands")
    p.add_argument("--stage", help="the same for the camera on the robot")
    p.add_argument("--yaw", type=float, default=0.0, help="hand camera's viewing direction, deg (camera_roles.py)")
    args = p.parse_args()

    found = {}
    for d in rs.context().query_devices():
        model = d.get_info(rs.camera_info.name).split()[-1]
        serial = d.get_info(rs.camera_info.serial_number)
        found[serial] = model
        usb = d.get_info(rs.camera_info.usb_type_descriptor)
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        pipe.start(cfg)
        for _ in range(15):
            frames = pipe.wait_for_frames(3000)
        pipe.stop()
        out = REPO / "data" / "runs" / f"cam_{model}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.asanyarray(frames.get_color_frame().get_data()))
        print(f"{model}  serial ..{serial[-4:]}  USB {usb}{'' if usb.startswith('3') else '  <- too slow for the hand camera'}  {out}")

    if not args.hand:
        return

    def pick(key: str) -> str:
        hits = [s for s, m in found.items() if m == key or s.endswith(key)]
        if len(hits) != 1:
            sys.exit(f"'{key}' matches {len(hits)} cameras")
        return hits[0]

    roles = {"hand": pick(args.hand), "hand_yaw_deg": args.yaw}
    if args.stage:
        roles["stage"] = pick(args.stage)
    camera_roles.FILE.write_text(yaml.safe_dump(roles, sort_keys=False))
    print(f"wrote {camera_roles.FILE}: hand {found[roles['hand']]}, yaw {args.yaw:g} deg"
          + (f", stage {found[roles['stage']]}" if args.stage else ""))


if __name__ == "__main__":
    main()
