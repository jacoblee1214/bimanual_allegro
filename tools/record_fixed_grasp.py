#!/usr/bin/env python3
"""
record_fixed_grasp.py — the wrist kept still while the hand closes: how much does the measured
wrist orientation move on its own?

For docs/13_wrist_rotation.md. In ego_turns2 the operator turned the wrist while grasping, so
that clip cannot tell a measurement error from a real turn. Here the forearms rest on the desk
and the wrists do not turn; whatever the orientation does in `grasp` and `pinch` is error.
Colour only (USB 2 is enough), the hand camera (vision/camera_roles.py). Camera only: no robot.
Every phase is spoken (Korean).

  5 s  ready  forearms on the desk, both hands open, in view
  5 s  still  hold still
 15 s  grasp  fist, open, slowly, 5 times; the wrists do not turn
 10 s  pinch  thumb and index together, open, slowly, 5 times

Then it prints, per hand and phase, how far the orientation went from that phase's start.

Usage (with .venv-vision):
    tools/record_fixed_grasp.py [--name fixed_grasp]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from spoken_phases import say  # noqa: E402
from vision import camera_roles  # noqa: E402
from vision.camera import CameraCalibration  # noqa: E402
from vision.hand_tracker import HandTracker  # noqa: E402

PHASES = (("ready", 5.0, "READY: forearms on the desk, hands open", "준비. 팔뚝을 책상에 올리고, 양손을 편 채 카메라에 보여 주세요."),
          ("still", 5.0, "hold STILL", "그대로 멈춰 주세요."),
          ("grasp", 15.0, "FIST - OPEN, slowly, 5 times; wrists do NOT turn", "손목은 돌리지 말고, 주먹 쥐었다 펴기를 천천히 다섯 번."),
          ("pinch", 10.0, "PINCH - OPEN, slowly, 5 times", "손목은 그대로, 엄지와 검지를 붙였다 떼기를 천천히 다섯 번."))
W, H, FPS = 640, 480, 30


def record(out: Path, scale: float, quiet: bool):
    pipe, cfg = rs.pipeline(), rs.config()
    camera_roles.use(cfg)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    intr = pipe.start(cfg).get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    video = cv2.VideoWriter(str(out / "color.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    frames, t0 = [], time.monotonic()
    try:
        for _ in range(30):                                  # let auto exposure settle
            pipe.wait_for_frames(3000)
        for name, length, text, speech in PHASES:
            if not quiet:
                say(speech)
            end = time.monotonic() + length * scale
            while time.monotonic() < end:
                colour = np.asanyarray(pipe.wait_for_frames(3000).get_color_frame().get_data())
                video.write(colour)
                frames.append((time.monotonic() - t0, name))
                preview = colour.copy()
                cv2.putText(preview, f"{text}  ({end - time.monotonic():.0f}s)", (10, 30), 0, 0.6, (0, 0, 255), 2)
                cv2.imshow("fixed grasp", preview)
                cv2.waitKey(1)
    finally:
        pipe.stop()
        video.release()
        cv2.destroyAllWindows()
    if not quiet:
        say("녹화 끝났습니다")
    meta = {"frames": [{"t": round(t, 4), "phase": p} for t, p in frames],
            "color": {"width": W, "height": H, "fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}}
    (out / "meta.json").write_text(json.dumps(meta))
    return meta


def analyse(out: Path, meta: dict) -> None:
    c = meta["color"]
    K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
    tracker = HandTracker(CameraCalibration((W, H), K, np.zeros(5)), gpu=True)
    video = cv2.VideoCapture(str(out / "color.avi"))
    rows = {"left": [], "right": []}                         # (phase, rotation or None)
    for frame in meta["frames"]:
        ok, image = video.read()
        if not ok:
            break
        hands = tracker.process(image, frame["t"])
        for side in rows:
            hand = hands.get(side)
            rows[side].append((frame["phase"], hand.wrist.rotation if hand and hand.wrist else None))
    tracker.close()
    result = {}
    print("orientation, degrees from the phase's first pose (in grasp and pinch this is all error):")
    for side, seq in rows.items():
        for name, *_ in PHASES[1:]:
            Rs = [R for p, R in seq if p == name]
            found = [R for R in Rs if R is not None]
            if len(found) < 5:
                print(f"  {side:5s} {name:5s} seen {len(found)}/{len(Rs)} frames: too few")
                continue
            S = Rotation.from_matrix(np.array(found))
            away = np.degrees((S * S[0].inv()).magnitude())
            step = np.degrees((S[1:] * S[:-1].inv()).magnitude())
            result[f"{side}_{name}"] = {"seen": len(found), "frames": len(Rs),
                                        "from_start_p50_p95_max": [round(float(v), 1) for v in (*np.percentile(away, [50, 95]), away.max())],
                                        "step_p95": round(float(np.percentile(step, 95)), 1), "steps_over_20": int((step > 20).sum())}
            r = result[f"{side}_{name}"]
            print(f"  {side:5s} {name:5s} seen {len(found)}/{len(Rs)}  from start p50/p95/max {r['from_start_p50_p95_max']}"
                  f"  step p95 {r['step_p95']}  steps over 20: {r['steps_over_20']}")
    (out / "result.json").write_text(json.dumps(result, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="fixed_grasp")
    p.add_argument("--test", action="store_true", help="1/5 of the times, no speech: to try the tool")
    p.add_argument("--analyse-only", action="store_true", help="analyse a clip that is already recorded")
    args = p.parse_args()
    out = REPO / "data" / "clips" / args.name
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((out / "meta.json").read_text()) if args.analyse_only else record(out, 0.2 if args.test else 1.0, args.test)
    analyse(out, meta)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
