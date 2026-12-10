#!/usr/bin/env python3
"""
calibrate_camera_yaw.py — find where the hand camera looks, from one gesture of the operator.

The arm follows the hand's motion turned from the camera's frame to the robot's. The tilt comes
from the camera's accelerometer; which way is "forward" does not, when the camera is not over
the operator's head. Here the operator stands where they will operate, holds both hands still,
then pushes them straight FORWARD by about 20 cm and holds. The direction the hands went, seen
by the camera and levelled with gravity, is the operator's forward: that gives hand_yaw_deg
(vision/camera_roles.py), written to config/cameras.local.yaml.

Spoken (Korean). Hand camera only, colour and depth (USB 3): no robot.

Usage (with .venv-vision):
    tools/calibrate_camera_yaw.py            # measures and writes
    tools/calibrate_camera_yaw.py --dry      # measures and prints only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from measure_camera_tilt import mapping_from_up  # noqa: E402
from spoken_phases import say  # noqa: E402
from vision import camera_roles  # noqa: E402
from vision.hand_tracker import HandTracker  # noqa: E402

W, H = 640, 480
PHASES = (("ready", 4.0, "BOTH hands in view, hold STILL", "양손을 카메라에 보여 주고 그대로 멈춰 주세요."),
          ("push", 3.0, "PUSH both hands straight FORWARD, 20 cm", "양손을 앞으로 똑바로 이십 센티미터 밀어 주세요."),
          ("hold", 3.0, "HOLD there", "그대로 멈춰 주세요."))


def yaw_from_push(start: np.ndarray, end: np.ndarray, up_cam: np.ndarray) -> tuple[float, float, float]:
    """(yaw deg, horizontal length m, vertical part m) of the push start -> end, camera optical frame."""
    d = mapping_from_up(up_cam) @ (end - start)      # x: the camera's levelled viewing direction, y: its left, z: up
    return float(np.degrees(np.arctan2(-d[1], d[0]))), float(np.hypot(d[0], d[1])), float(d[2])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry", action="store_true", help="print the result, do not write it")
    args = p.parse_args()
    pipe, cfg = rs.pipeline(), rs.config()
    camera_roles.use(cfg)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.accel)
    profile = pipe.start(cfg)
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color.get_intrinsics()
    R_ac = np.array(profile.get_stream(rs.stream.accel).get_extrinsics_to(color).rotation).reshape(3, 3).T
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align, tracker = rs.align(rs.stream.color), HandTracker(gpu=True)
    accel, points, pictures = [], {name: [] for name, *_ in PHASES}, {}
    try:
        for _ in range(30):
            pipe.wait_for_frames(3000)
        for name, length, text, speech in PHASES:
            say(speech)
            end = time.monotonic() + length
            while time.monotonic() < end:
                frames = pipe.wait_for_frames(3000)
                a = frames.first_or_default(rs.stream.accel)
                if a:
                    m = a.as_motion_frame().get_motion_data()
                    accel.append([m.x, m.y, m.z])
                frames = align.process(frames)
                c, d = frames.get_color_frame(), frames.get_depth_frame()
                if not c or not d:
                    continue
                image = np.asanyarray(c.get_data()).copy()
                depth = np.asanyarray(d.get_data()) * scale
                found = []
                for hand in tracker.detect(image, time.monotonic()):
                    u, v = (hand.image_landmarks[[0, 5, 9, 13, 17], :2].mean(0) * (W, H)).astype(int)   # palm centre
                    patch = depth[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5]
                    if patch.size and (patch > 0).any():
                        z = float(np.median(patch[patch > 0]))
                        found.append([(u - intr.ppx) / intr.fx * z, (v - intr.ppy) / intr.fy * z, z])
                        cv2.circle(image, (int(u), int(v)), 10, (0, 255, 0), 3)
                if len(found) == 2 and time.monotonic() > end - length + 1.0:       # the first second: getting there
                    points[name].append(np.mean(found, axis=0))
                    pictures[name] = image.copy()
                cv2.putText(image, f"{text}  ({end - time.monotonic():.0f}s)", (10, 30), 0, 0.7, (0, 0, 255), 2)
                cv2.imshow("camera yaw", cv2.resize(image, (1280, 960)))
                cv2.waitKey(1)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    if len(points["ready"]) < 20 or len(points["hold"]) < 20:
        say("양손이 충분히 보이지 않았습니다. 다시 해 주세요.")
        sys.exit(f"[!] both hands seen in {len(points['ready'])} still frames and {len(points['hold'])} hold frames: need 20 each")
    out = REPO / "data" / "runs" / "camera_yaw"          # what was seen, to check the result against
    out.mkdir(parents=True, exist_ok=True)
    for name in ("ready", "hold"):
        cv2.imwrite(str(out / f"{name}.jpg"), pictures[name])
    np.savez(out / "points.npz", ready=np.array(points["ready"]), hold=np.array(points["hold"]), accel=np.array(accel))
    print(f"hands' distance from the camera: {np.median(points['ready'], 0)[2]:.2f} m still -> {np.median(points['hold'], 0)[2]:.2f} m pushed"
          f"  (pictures in {out})")
    yaw, length, vertical = yaw_from_push(np.median(points["ready"], 0), np.median(points["hold"], 0), R_ac @ np.mean(accel, 0))
    print(f"the hands went {length * 100:.0f} cm forward and {vertical * 100:+.0f} cm up")
    print(f"hand_yaw_deg: {yaw:.0f}   (0: camera looks the way the operator does; 180: it faces them; 90: from their right)")
    if length < 0.10:
        say("손이 십 센티미터도 움직이지 않았습니다. 다시 해 주세요.")
        sys.exit("[!] the push was under 10 cm: too short to trust; nothing written")
    if not args.dry:
        roles = camera_roles.cameras()
        roles["hand_yaw_deg"] = round(yaw, 1)
        camera_roles.FILE.write_text(yaml.safe_dump(roles, sort_keys=False))
        print(f"wrote {camera_roles.FILE}")
    say("측정 끝났습니다")


if __name__ == "__main__":
    main()
